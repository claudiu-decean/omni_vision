"""What gets exported (``ExportWrapper``) and how its outputs are compared."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor, nn

from omni_vision.core.errors import ExportParityError
from omni_vision.core.types import IMAGE
from omni_vision.models.omni import OmniModel

KINDS = ("summary", "dense")
Array = npt.NDArray[Any]


class ExportWrapper(nn.Module):
    """``image [1,3,H,W]`` in [0,1] -> flat tuple of ``<task>.summary, <task>.dense, ...``."""

    def __init__(self, model: OmniModel) -> None:
        super().__init__()
        self.model = model
        self.output_names = [f"{task}.{kind}" for task in model.tasks for kind in KINDS]

    def forward(self, image: Tensor) -> tuple[Tensor, ...]:
        out = self.model({IMAGE: image})
        return tuple(out[task][kind] for task in self.model.tasks for kind in KINDS)

    @torch.no_grad()
    def reference(self, image: Tensor) -> dict[str, Array]:
        """PyTorch outputs by name, to compare an exported model with."""
        return {n: o.numpy() for n, o in zip(self.output_names, self(image), strict=True)}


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
) -> dict[str, Parity]:
    """Measure each output's error; raise ``ExportParityError`` if any is over a given limit."""
    result, failed = {}, []
    for name, ref in want.items():
        err = float(np.abs(ref.astype(np.float64) - got[name]).max())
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
