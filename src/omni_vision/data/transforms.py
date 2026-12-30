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


def _cover_size(image_hw: tuple[int, int], size: tuple[int, int]) -> tuple[int, int]:
    """Smallest size of the image, at its own aspect ratio, that covers ``size``."""
    (ih, iw), (h, w) = image_hw, size
    scale = max(h / ih, w / iw)
    return max(h, math.ceil(ih * scale)), max(w, math.ceil(iw * scale))


def eval_image_matrix(image_hw: tuple[int, int], size: tuple[int, int]) -> Tensor:
    """``[4, 4]`` float64 matrix from full-size to transformed pixels, without augmentation.

    It applies to ``(u * depth, v * depth, depth, 1)``. Pixel centers have integer coordinates,
    so ``grid_sample(align_corners=False)`` needs ``(u + 0.5) / W * 2 - 1``.
    """
    (ih, iw), (h, w) = image_hw, size
    rh, rw = _cover_size(image_hw, size)
    sx, sy = rw / iw, rh / ih
    top, left = round((rh - h) / 2.0), round((rw - w) / 2.0)  # as torchvision's CenterCrop
    out = torch.eye(4, dtype=torch.float64)
    out[0, 0], out[1, 1] = sx, sy
    out[0, 2], out[1, 2] = (sx - 1) / 2 - left, (sy - 1) / 2 - top
    return out


class ResizeCover(torch.nn.Module):
    """Resize so the image covers ``(h, w)``, keeping its aspect ratio."""

    def __init__(self, size: tuple[int, int]) -> None:
        super().__init__()
        self.size = size

    def forward(self, img: Image.Image) -> Image.Image:
        new = list(_cover_size((img.height, img.width), self.size))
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


def build_multiview_transform(
    image_size: tuple[int, int], *, augment: bool
) -> Callable[[Image.Image], Tensor]:
    """Like :func:`build_transform`, but ``augment`` changes only colors.

    Pixels therefore stay where :func:`eval_image_matrix` says.
    """
    resize = build_transform(image_size, augment=False)
    if not augment:
        return resize
    transform: Callable[[Image.Image], Tensor] = v2.Compose(
        [v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2), resize]
    )
    return transform
