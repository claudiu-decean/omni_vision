"""Shared data contracts between data, model, tasks and teachers (see design.md, Interfaces)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from torch import Tensor

# "image": Tensor[B,3,H,W] float32 in [0,1] (each network normalizes internally);
# other modality keys (e.g. "lidar"); "meta": list[dict]; offline teacher targets under
# "teacher/<name>/summary" and "teacher/<name>/dense".
Batch = dict[str, Any]

TeacherOutput = dict[str, Tensor]  # {"summary": [B,D], "dense": [B,D,h,w]}
TaskOutput = dict[str, Tensor]  # task-specific; distillation: {"summary", "dense"}
ModelOutput = dict[str, TaskOutput]  # keyed by task name

IMAGE = "image"
META = "meta"
BOXES_3D = "boxes_3d"
LABELS_3D = "labels_3d"
# Camera images come as [T,N,3,H,W], the current frame last, with these keys (design.md, D2):
EGO2IMG = "ego2img"  # [T,N,4,4]: each frame's own ego frame at its lidar time -> pixels
EGO_MOTION = "ego_motion"  # [T-1,4,4]: current ego frame -> each history ego frame
HISTORY_VALID = "history_valid"  # bool [T-1]: false where the scene has no such frame
# Kept as one entry per sample, because their lengths differ or they are not tensors.
LIST_KEYS = frozenset({META, BOXES_3D, LABELS_3D})


def teacher_key(teacher: str, kind: str) -> str:
    """Batch key for an offline teacher target, e.g. ``teacher/dinov3/summary``."""
    if kind not in ("summary", "dense"):
        raise ValueError(f"teacher target kind must be 'summary' or 'dense', got {kind!r}")
    return f"teacher/{teacher}/{kind}"


@dataclass
class ViewGeometry:
    """Where the cameras of the current frame look."""

    ego2img: Tensor  # [B,N,4,4]: ego frame at the lidar time -> pixels of the network input
    focal: Tensor  # [B,N], in pixels of the network input
    image_size: tuple[int, int]  # H, W


@dataclass
class Features:
    """What the shared network gives every task head.

    With several cameras, the image maps have ``B*N`` entries: all cameras of sample 0 first.
    """

    dense: Tensor  # [B, C_n, H/16, W/16]
    summary: Tensor  # [B, C_s]
    pyramid: list[Tensor] = field(default_factory=list)  # backbone stages, strides 4/8/16/32
    levels: list[Tensor] = field(default_factory=list)  # [B*N, C_n, h, w] at neck.level_strides
    views: ViewGeometry | None = None
    bev: Tensor | None = None  # [B, C_b, Hb, Wb]
