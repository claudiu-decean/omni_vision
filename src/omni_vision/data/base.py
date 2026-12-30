"""``DatasetAdapter``: the interface every image dataset implements."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image
from torch.utils.data import Dataset

from omni_vision.core.types import IMAGE, META
from omni_vision.data.transforms import build_transform

SPLITS = ("train", "val")


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    meta: dict[str, str]  # at least `sample_token` and `camera`, unique together


class DatasetAdapter(Dataset[dict[str, Any]]):
    """Loads and transforms the image records that a subclass lists for a split.

    To add a dataset, list its records and pass them to ``super().__init__``. Decorate
    the class with ``@register("dataset", "<name>")`` and add it to
    ``omni_vision.components.BUILTINS``.
    """

    def __init__(
        self, records: list[ImageRecord], split: str, image_size: Sequence[int], augment: bool
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        self.split, self.records = split, records
        self.transform = build_transform(image_size, augment=augment and split == "train")

    def __len__(self) -> int:
        return len(self.records)

    def meta(self, i: int) -> dict[str, str]:
        """A sample's metadata, without reading its image."""
        return dict(self.records[i].meta)

    def __getitem__(self, i: int) -> dict[str, Any]:
        record = self.records[i]
        with Image.open(record.path) as img:
            image = self.transform(img.convert("RGB"))
        return {IMAGE: image, META: self.meta(i)}
