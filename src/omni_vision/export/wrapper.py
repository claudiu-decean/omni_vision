"""What gets exported (``ExportWrapper``) and how its outputs are compared."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor, nn

from omni_vision.core.errors import ConfigError, ExportParityError, MissingModalityError
from omni_vision.core.geometry import camera_ring, rigid_transform
from omni_vision.core.types import EGO2IMG, EGO_MOTION, HISTORY_VALID, IMAGE
from omni_vision.models.omni import OmniModel
from omni_vision.tasks.base import Task
from omni_vision.training.checkpoint import LoadedStudent

Array = npt.NDArray[Any]


class ExportWrapper(nn.Module):
    """The model with tensors in and a flat tuple out, as ONNX and CoreML need it (ADR-0007).

    A student takes ``image [1,3,H,W]`` in [0,1]. A detector takes one sample as the datasets give
    it, without a batch axis: ``image [T,N,3,H,W]``, ``ego2img [T,N,4,4]`` and, with history,
    ``ego_motion [T-1,4,4]`` and ``history_valid [T-1]``; the outputs of its BEV tasks have no batch
    axis either.
    Outputs are ``<task>.<output>``; tasks that only help training are left out.
    """

    def __init__(self, model: OmniModel) -> None:
        super().__init__()
        self.model = model
        self.tasks = [n for n, t in model.tasks.items() if not getattr(t, "training_only", False)]
        if not self.tasks:
            raise ConfigError("nothing to export: every task of this model is only for training")
        self.sample = model.bev_encoder is not None
        self.input_names = [IMAGE, *([EGO2IMG] if self.sample else [])]
        if model.temporal is not None:
            self.input_names += [EGO_MOTION, HISTORY_VALID]
        self.angles = {
            f"{name}.{output}": column
            for name in self.tasks
            for output, column in getattr(model.tasks[name], "export_angles", {}).items()
        }
        self.output_names: list[str] = []  # set by a call; tracing does not keep it

    def forward(self, *inputs: Tensor) -> tuple[Tensor, ...]:
        given = dict(zip(self.input_names, inputs, strict=True))
        tasks = {name: cast(Task, self.model.tasks[name]) for name in self.tasks}
        for name, task in tasks.items():
            for modality in task.requires:
                if modality not in given:
                    raise MissingModalityError(name, modality, list(given))
        features = self.model.sample_features if self.sample else self.model.features
        f = features(given)
        outputs: dict[str, Tensor] = {}
        for name, task in tasks.items():
            out = task(f)
            export = getattr(task, "export_outputs", None)  # a task need not derive from Task
            # Only a BEV task has the sample on its first axis; others have the cameras there.
            strip = self.sample and getattr(task, "reads_bev", False)
            for key, value in (export(out) if export else out).items():
                outputs[f"{name}.{key}"] = value[0] if strip else value
        self.output_names = list(outputs)
        return tuple(outputs.values())

    @torch.no_grad()
    def reference(self, *inputs: Tensor) -> dict[str, Array]:
        """PyTorch outputs by name, to compare an exported model with."""
        values = [o.numpy() for o in self(*inputs)]
        return dict(zip(self.output_names, values, strict=True))


def example_inputs(student: LoadedStudent, seed: int) -> dict[str, Tensor]:
    """Random inputs of the sizes of training, by name.

    Seed 0 is traced. Other seeds have other images and, for a detector, wider cameras that are
    turned and see more BEV cells, and another motion. Seed 1 has no valid history, the others do.
    This catches values fixed by tracing.
    """
    data = student.cfg["data"]
    h, w = data["image_size"]
    generator = torch.Generator().manual_seed(seed)
    if student.model.bev_encoder is None:
        return {IMAGE: torch.rand(1, 3, h, w, generator=generator)}
    cameras = data["cameras"]
    n = cameras if isinstance(cameras, int) else len(cameras)
    t = 1 + (student.model.history if student.model.temporal is not None else 0)
    ego2img = camera_ring(n, (h, w))
    if seed:
        turn = rigid_transform([math.cos(0.2), 0, 0, math.sin(0.2)], [0.5, -0.3, 0.1])
        wider = torch.tensor([[0.8, 0, 0.1 * w, 0], [0, 0.8, 0.1 * h, 0], [0, 0, 1, 0]])
        ego2img = torch.cat([wider, ego2img.new_tensor([[0, 0, 0, 1]])]) @ ego2img @ turn.float()
    inputs = {
        IMAGE: torch.rand(t, n, 3, h, w, generator=generator),
        EGO2IMG: ego2img.expand(t, n, 4, 4).clone(),
    }
    if student.model.temporal is not None:
        angle = 0.05 * (1 + seed) / 2  # half the turn
        motion = rigid_transform([math.cos(angle), 0, 0, math.sin(angle)], [-2.0 - seed, 0.2, 0])
        inputs[EGO_MOTION] = motion.float().expand(t - 1, 4, 4).clone()
        inputs[HISTORY_VALID] = torch.full((t - 1,), seed != 1)
    return inputs


@dataclass(frozen=True)
class Parity:
    absolute: float  # largest absolute error
    relative: float  # the same, divided by the reference's largest absolute value


def check_parity(
    want: Mapping[str, Array],
    got: Mapping[str, Array],
    *,
    absolute: float | None = None,
    relative: float | None = None,
    angles: Mapping[str, int] | None = None,
) -> dict[str, Parity]:
    """Measure each output's error; raise ``ExportParityError`` if any is over a given limit.

    ``angles`` names the outputs whose last axis has an angle in radians, and its column there, so
    that pi and -pi count as equal.
    """
    result, failed = {}, []
    for name, ref in want.items():
        difference = ref.astype(np.float64) - got[name]
        if angles and name in angles:
            column = difference[..., angles[name]]
            difference[..., angles[name]] = (column + np.pi) % (2 * np.pi) - np.pi
        err = float(np.abs(difference).max())
        p = result[name] = Parity(err, err / max(float(np.abs(ref).max()), 1e-12))
        # `not <=` also catches NaN
        if (absolute is not None and not p.absolute <= absolute) or (
            relative is not None and not p.relative <= relative
        ):
            failed.append(f"{name}: abs {p.absolute:.3g}, rel {p.relative:.3g}")
    if failed:
        limits = ", ".join(
            f"{k} {v:g}" for k, v in (("abs", absolute), ("rel", relative)) if v is not None
        )
        raise ExportParityError(
            f"exported model differs from PyTorch (limit: {limits}): {'; '.join(failed)}"
        )
    return result


def keep_worst(worst: dict[str, Parity], parity: Mapping[str, Parity]) -> None:
    """Keep in ``worst`` the largest error of each output."""
    for name, p in parity.items():
        if name not in worst or p.absolute > worst[name].absolute:
            worst[name] = p
