"""Image transforms. Teachers and student see the same tensor, so there is no normalization here."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch
from PIL import Image
from torch import Tensor
from torchvision.transforms import v2

# Names the un-augmented transform in teacher-cache manifests. Change it when its pixels change.
EVAL_TRANSFORM = "resize-cover-center-crop-v1"


class ResizeCover(torch.nn.Module):
    """Resize so the image covers ``(h, w)``, keeping its aspect ratio."""

    def __init__(self, size: tuple[int, int]) -> None:
        super().__init__()
        self.size = size

    def forward(self, img: Image.Image) -> Image.Image:
        h, w = self.size
        scale = max(h / img.height, w / img.width)
        new = [max(h, math.ceil(img.height * scale)), max(w, math.ceil(img.width * scale))]
        out: Image.Image = v2.functional.resize(img, new, antialias=True)
        return out


def build_transform(image_size: Sequence[int], *, augment: bool) -> Callable[[Image.Image], Tensor]:
    """RGB image -> float32 ``[3, H, W]`` in [0, 1].

    ``augment``: random resized crop (area 0.6-1, close to the target aspect ratio) and a
    horizontal flip. Otherwise: resize and center crop, which is deterministic.
    """
    h, w = int(image_size[0]), int(image_size[1])
    if augment:
        ratio = w / h
        spatial = [
            v2.RandomResizedCrop(
                (h, w), scale=(0.6, 1.0), ratio=(0.95 * ratio, 1.05 * ratio), antialias=True
            ),
            v2.RandomHorizontalFlip(),
        ]
    else:
        spatial = [ResizeCover((h, w)), v2.CenterCrop((h, w))]
    transform: Callable[[Image.Image], Tensor] = v2.Compose(
        [*spatial, v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]
    )
    return transform
