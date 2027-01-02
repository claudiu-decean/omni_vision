"""Load the trained student from a checkpoint, without its teachers (design D11)."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor

from omni_vision.core.errors import ConfigError
from omni_vision.models.omni import OmniModel, build_model
from omni_vision.models.select import select_modules
from omni_vision.utils.redact import redact

MODEL_PREFIX = "model."
TEACHER_DIMS = "teacher_dims"
EMA_WEIGHTS = "ema"
DATA_HISTORY = "data_history"

Weights = Literal["auto", "ema", "raw"]


@dataclass(frozen=True)
class LoadedStudent:
    model: OmniModel  # in eval mode, on the CPU
    cfg: dict[str, Any]  # the resolved training config
    teacher_dims: dict[str, int]
    data_history: list[dict[str, Any]]  # the data of all runs that led to it


def read_checkpoint(path: str | Path) -> dict[str, Any]:
    """Read a training checkpoint on the CPU, without running any pickled code."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"checkpoint not found: {path}")
    # The rule flags every torch.load; weights_only=True refuses pickled code (design D11).
    # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    missing = [k for k in ("hyper_parameters", TEACHER_DIMS, "state_dict") if k not in ckpt]
    if missing:
        raise ConfigError(
            f"{path} is not an omni-vision training checkpoint (missing: {', '.join(missing)})"
        )
    checkpoint: dict[str, Any] = ckpt
    return checkpoint


def student_weights(
    ckpt: Mapping[str, Any], path: str | Path, weights: Weights = "auto"
) -> dict[str, Tensor]:
    """The student's state dict; ``auto`` uses the averaged (EMA) weights if there are any."""
    ema: dict[str, Tensor] | None = ckpt.get(EMA_WEIGHTS)
    if weights == "ema" and not ema:
        raise ConfigError(f"{path} has no EMA weights; it was trained with ema_decay=null")
    if ema and weights != "raw":
        return ema
    state = ckpt["state_dict"]
    return {k.removeprefix(MODEL_PREFIX): v for k, v in state.items() if k.startswith(MODEL_PREFIX)}


def data_record(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """What a run trains on. Folders are absolute, so the record holds in any working folder."""
    data = dict(redact(cfg["data"]))
    if data.get("root"):
        data["root"] = str(Path(data["root"]).absolute())
    return {"seed": cfg["seed"], "data": data}


def data_history(ckpt: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The records of all runs that led to a checkpoint, oldest first, its own run last."""
    return list(ckpt.get(DATA_HISTORY) or [data_record(ckpt["hyper_parameters"])])


def weight_differences(target: Mapping[str, Tensor], source: Mapping[str, Tensor]) -> list[str]:
    return [
        *(f"missing in the checkpoint: {k}" for k in target if k not in source),
        *(f"not in the model: {k}" for k in source if k not in target),
        *(
            f"size mismatch for {k}: {tuple(source[k].shape)} in the checkpoint, "
            f"{tuple(v.shape)} in the model"
            for k, v in target.items()
            if k in source and v.shape != source[k].shape
        ),
    ]


def check_cameras(
    model: OmniModel, names: Sequence[str], data: Mapping[str, Any], source: Mapping[str, Any]
) -> None:
    """Refuse a camera embedding, if ``names`` has it, that was trained for other cameras.

    It belongs to the cameras by position, so another order would give wrong boxes, not an error.
    ``data`` and ``source`` are the data settings of this run and of the checkpoint.
    """
    if "bev_encoder" not in names or getattr(model.bev_encoder, "camera_embedding", None) is None:
        return
    ours, theirs = data.get("cameras"), source.get("cameras")
    if ours != theirs:
        raise ConfigError(
            f"data.cameras is {ours}, but the camera embedding of the checkpoint was trained with "
            f"{theirs}, in this order; use the same, or do not copy bev_encoder"
        )


def init_modules(
    model: OmniModel,
    path: str | Path,
    names: Sequence[str],
    weights: Weights = "auto",
    data: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Copy the weights of the modules at ``names`` from a checkpoint into ``model``.

    Each module must match exactly. All are compared first, so an error leaves ``model`` as it was.
    Returns the data that the weights were trained on (see ``data_history``). ``data`` are this
    run's data settings, to compare the cameras.
    """
    modules = select_modules(model, names, key="init.modules")
    ckpt = read_checkpoint(path)
    state = student_weights(ckpt, path, weights)
    parts: dict[str, dict[str, Tensor]] = {}
    for name, module in modules.items():
        prefix = f"{name}."
        part = {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
        if not part:
            raise ConfigError(f"init.modules: {path} has no weights for '{name}'")
        if problems := weight_differences(module.state_dict(), part):
            shown = "\n  ".join(problems[:5])
            more = f"\n  and {len(problems) - 5} more" if len(problems) > 5 else ""
            raise ConfigError(f"init.modules: '{name}' does not match {path}:\n  {shown}{more}")
        parts[name] = part
    if data is not None:
        check_cameras(model, names, data, ckpt["hyper_parameters"]["data"])
    for name, module in modules.items():
        module.load_state_dict(parts[name])
    model.invalidate_frozen_cache()
    return data_history(ckpt)


def without_pretrained(model_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of ``cfg.model`` that builds the student without downloading a backbone."""
    model_cfg = copy.deepcopy(dict(model_cfg))
    for encoder in model_cfg["encoders"].values():
        if "pretrained" in encoder:
            encoder["pretrained"] = False
    return model_cfg


def load_student(path: str | Path, weights: Weights = "auto") -> LoadedStudent:
    """Rebuild the student from the checkpoint's config and load its weights.

    No teacher is built and no backbone is downloaded: the checkpoint has everything needed.
    """
    ckpt = read_checkpoint(path)
    cfg: dict[str, Any] = ckpt["hyper_parameters"]
    dims = dict(ckpt[TEACHER_DIMS])
    model = build_model(without_pretrained(cfg["model"]), cfg["tasks"], dims)
    model.load_state_dict(student_weights(ckpt, path, weights))
    return LoadedStudent(model.eval(), cfg, dims, data_history(ckpt))
