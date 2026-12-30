"""Load the trained student from a checkpoint, without its teachers (design D11)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from omni_vision.core.errors import ConfigError
from omni_vision.models.omni import OmniModel, build_model

MODEL_PREFIX = "model."
TEACHER_DIMS = "teacher_dims"


@dataclass(frozen=True)
class LoadedStudent:
    model: OmniModel  # in eval mode, on the CPU
    cfg: dict[str, Any]  # the resolved training config
    teacher_dims: dict[str, int]


def load_student(path: str | Path) -> LoadedStudent:
    """Rebuild the student from the checkpoint's config and load its weights.

    No teacher is built and no backbone is downloaded: the checkpoint has everything needed.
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
    weights = {
        k.removeprefix(MODEL_PREFIX): v
        for k, v in ckpt["state_dict"].items()
        if k.startswith(MODEL_PREFIX)
    }
    model.load_state_dict(weights)
    return LoadedStudent(model.eval(), cfg, dims)
