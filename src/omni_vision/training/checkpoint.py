"""Load the trained student from a checkpoint, without its teachers (design D11)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch

from omni_vision.core.errors import ConfigError
from omni_vision.models.omni import OmniModel, build_model

MODEL_PREFIX = "model."
TEACHER_DIMS = "teacher_dims"
EMA_WEIGHTS = "ema"


@dataclass(frozen=True)
class LoadedStudent:
    model: OmniModel  # in eval mode, on the CPU
    cfg: dict[str, Any]  # the resolved training config
    teacher_dims: dict[str, int]


def load_student(
    path: str | Path, weights: Literal["auto", "ema", "raw"] = "auto"
) -> LoadedStudent:
    """Rebuild the student from the checkpoint's config and load its weights.

    No teacher is built and no backbone is downloaded: the checkpoint has everything needed.
    ``auto`` uses the averaged (EMA) weights when the checkpoint has them.
    """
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
    cfg: dict[str, Any] = ckpt["hyper_parameters"]
    model_cfg = copy.deepcopy(cfg["model"])
    for encoder in model_cfg["encoders"].values():
        if "pretrained" in encoder:
            encoder["pretrained"] = False
    dims = dict(ckpt[TEACHER_DIMS])
    model = build_model(model_cfg, cfg["tasks"], dims)
    ema = ckpt.get(EMA_WEIGHTS)
    if weights == "ema" and not ema:
        raise ConfigError(f"{path} has no EMA weights; it was trained with ema_decay=null")
    if ema and weights != "raw":
        model.load_state_dict(ema)
    else:
        prefix = MODEL_PREFIX
        raw = {
            k.removeprefix(prefix): v for k, v in ckpt["state_dict"].items() if k.startswith(prefix)
        }
        model.load_state_dict(raw)
    return LoadedStudent(model.eval(), cfg, dims)
