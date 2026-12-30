"""``image_folder``: every JPEG or PNG under a directory, with a random val split."""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path

from omni_vision.core.errors import ConfigError, DatasetNotFoundError
from omni_vision.core.registry import register
from omni_vision.data.base import DatasetAdapter, ImageRecord

EXTENSIONS = (".jpg", ".jpeg", ".png")


@register("dataset", "image_folder")
class ImageFolderDataset(DatasetAdapter):
    """``val_fraction`` of the images (at least one) form the val split, chosen by ``seed``."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        val_fraction: float = 0.1,
        image_size: Sequence[int] = (256, 448),
        augment: bool = False,
        seed: int = 0,
    ) -> None:
        if not 0 < val_fraction < 1:
            raise ConfigError(f"data.val_fraction must be between 0 and 1, got {val_fraction}")
        self.root, self.val_fraction, self.seed = Path(root), val_fraction, seed
        super().__init__(self._list_records(split), split, image_size, augment)

    def _list_records(self, split: str) -> list[ImageRecord]:
        if not self.root.is_dir():
            raise DatasetNotFoundError(
                f"image folder {self.root} does not exist; set data.root or IMAGE_FOLDER_ROOT"
            )
        paths = sorted(p for p in self.root.rglob("*") if p.suffix.lower() in EXTENSIONS)
        if len(paths) < 2:
            raise ConfigError(
                f"{self.root} has {len(paths)} JPEG/PNG images; at least 2 are needed "
                "(one to train on, one to validate on)"
            )
        n_val = min(max(1, round(len(paths) * self.val_fraction)), len(paths) - 1)
        val = set(random.Random(self.seed).sample(range(len(paths)), n_val))  # noqa: S311 - a data split, not security
        return [
            ImageRecord(
                p, {"sample_token": p.relative_to(self.root).as_posix(), "camera": "image_folder"}
            )
            for i, p in enumerate(paths)
            if (i in val) == (split == "val")
        ]
