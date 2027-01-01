"""Built-in components, registered and ready to build.

Import ``build``/``available`` from here, not from ``omni_vision.core.registry``: importing
this module registers every built-in, so a config can name any of them. The registry
itself knows no components, which keeps ``core`` free of import cycles.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from torch import nn

from omni_vision.core.registry import available, build
from omni_vision.data.image_folder import ImageFolderDataset
from omni_vision.data.nuscenes import NuScenesDataset
from omni_vision.data.nuscenes_multiview import NuScenesMultiviewDataset
from omni_vision.data.synthetic import SyntheticDataset
from omni_vision.data.synthetic_multiview import SyntheticMultiviewDataset
from omni_vision.data.waymo import WaymoDataset
from omni_vision.losses.weighting import FixedWeighting, UncertaintyWeighting
from omni_vision.metrics.nuscenes import NuScenesDetection
from omni_vision.models.bev.bevformer import BevFormerEncoder
from omni_vision.models.bev.ipm import IpmEncoder
from omni_vision.models.bev.temporal import WarpConcatFusion
from omni_vision.models.detection.detr_head import DeformableDetrHead
from omni_vision.models.detection.matcher import HungarianMatcher
from omni_vision.models.encoders import DummyLidarEncoder, TimmImageEncoder
from omni_vision.models.fusion import SumFusion
from omni_vision.models.neck import FpnLiteNeck, FpnNeck
from omni_vision.tasks.detect_3d import Detect3DTask
from omni_vision.tasks.distill import DistillFeatureTask
from omni_vision.tasks.perspective_3d import Perspective3DTask
from omni_vision.teachers.dinov3 import DINOv3Teacher
from omni_vision.teachers.siglip2 import SigLIP2Teacher
from omni_vision.teachers.tiny import TinyViTTeacher

BUILTINS: tuple[type, ...] = (
    SyntheticDataset,
    SyntheticMultiviewDataset,
    NuScenesDataset,
    NuScenesMultiviewDataset,
    ImageFolderDataset,
    WaymoDataset,
    FixedWeighting,
    UncertaintyWeighting,
    DummyLidarEncoder,
    TimmImageEncoder,
    SumFusion,
    FpnLiteNeck,
    FpnNeck,
    IpmEncoder,
    BevFormerEncoder,
    WarpConcatFusion,
    DeformableDetrHead,
    HungarianMatcher,
    NuScenesDetection,
    DistillFeatureTask,
    Detect3DTask,
    Perspective3DTask,
    TinyViTTeacher,
    DINOv3Teacher,
    SigLIP2Teacher,
)


def build_teachers(cfg: Mapping[str, Any], only: Iterable[str] | None = None) -> nn.ModuleDict:
    """Build the teachers named in ``only`` (default: all) from ``cfg.teachers``."""
    keys = list(cfg) if only is None else list(only)
    return nn.ModuleDict({k: build("teacher", cfg[k], path=f"teachers.{k}") for k in keys})


__all__ = ["BUILTINS", "available", "build", "build_teachers"]
