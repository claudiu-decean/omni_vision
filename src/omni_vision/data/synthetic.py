"""``synthetic``: random images (and optional lidar maps) for tests and smoke runs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch.utils.data import Dataset

from omni_vision.core.registry import register
from omni_vision.core.types import IMAGE, META


@register("dataset", "synthetic")
class SyntheticDataset(Dataset[dict[str, Any]]):
    """Each sample is generated from ``(seed, split, index)``, so it is identical every epoch."""

    def __init__(
        self,
        split: str = "train",
        num_train: int = 64,
        num_val: int = 16,
        image_size: Sequence[int] = (256, 448),
        augment: bool = False,
        lidar_channels: int | None = None,
        seed: int = 0,
    ) -> None:
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        self.split, self.seed, self.lidar_channels = split, seed, lidar_channels
        self.n = num_train if split == "train" else num_val
        self.h, self.w = int(image_size[0]), int(image_size[1])

    def __len__(self) -> int:
        return self.n

    def meta(self, i: int) -> dict[str, str]:
        return {"sample_token": f"synthetic-{self.split}-{i}", "camera": "CAM_SYNTHETIC"}

    def __getitem__(self, i: int) -> dict[str, Any]:
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + (self.split == "val") * 7919 + i)
        sample: dict[str, Any] = {
            IMAGE: torch.rand(3, self.h, self.w, generator=g),
            META: self.meta(i),
        }
        if self.lidar_channels:
            sample["lidar"] = torch.rand(
                self.lidar_channels, self.h // 16, self.w // 16, generator=g
            )
        return sample
