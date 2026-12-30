"""Modality encoders (registry group ``modality``)."""

from __future__ import annotations

from typing import Any, ClassVar

import timm
import torch
from torch import Tensor, nn

from omni_vision.core.registry import register
from omni_vision.core.types import IMAGE

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ModalityEncoder(nn.Module):
    """Base for encoders. ``modality`` is the batch key the encoder reads."""

    modality: ClassVar[str]
    stride: int = 16
    out_channels: int


@register("modality", "timm_image")
class TimmImageEncoder(ModalityEncoder):
    """A timm backbone that takes RGB in [0, 1] and returns its last four stages.

    Inputs are normalized inside the module, so exported models take raw [0, 1] RGB.
    """

    modality: ClassVar[str] = IMAGE
    mean: Tensor
    std: Tensor

    def __init__(
        self,
        model_name: str = "convnext_tiny.fb_in22k",
        pretrained: bool = True,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        # Not every backbone accepts drop_path_rate, so it is passed only when it is used.
        drop_path: dict[str, Any] = {"drop_path_rate": drop_path_rate} if drop_path_rate else {}
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(-4, -3, -2, -1),  # strides 4-32; some backbones also have a stride 2
            **drop_path,
        )
        # Some backbones, such as swin, return [B, H, W, C].
        self.channels_last = bool(getattr(self.backbone, "output_fmt", "NCHW") == "NHWC")
        info: Any = self.backbone.feature_info
        self.channels: list[int] = [int(c) for c in info.channels()]
        self.strides: list[int] = [int(s) for s in info.reduction()]
        self.out_channels = self.channels[-1]
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def normalize(self, x: Tensor) -> Tensor:
        return (x - self.mean) / self.std

    def forward(self, x: Tensor) -> list[Tensor]:
        maps: list[Tensor] = list(self.backbone(self.normalize(x)))
        return [m.permute(0, 3, 1, 2) for m in maps] if self.channels_last else maps


@register("modality", "dummy_lidar")
class DummyLidarEncoder(ModalityEncoder):
    """Test double for a non-image modality: ``lidar`` [B, in_channels, h, w] -> one map.

    It proves new modalities plug in through config alone (AC2.3); fusion resizes its
    output to the stride-16 grid.
    """

    modality: ClassVar[str] = "lidar"

    def __init__(self, in_channels: int = 4, out_channels: int = 16) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.net = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.GELU())

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.net(x)
        return out
