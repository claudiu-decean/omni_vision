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
    """A timm backbone that takes RGB in [0, 1] and returns the 4-stage pyramid.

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
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
            drop_path_rate=drop_path_rate,
        )
        info: Any = self.backbone.feature_info
        self.channels: list[int] = [int(c) for c in info.channels()]
        self.out_channels = self.channels[-1]
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def normalize(self, x: Tensor) -> Tensor:
        return (x - self.mean) / self.std

    def forward(self, x: Tensor) -> list[Tensor]:
        return list(self.backbone(self.normalize(x)))
