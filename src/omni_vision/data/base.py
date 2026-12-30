"""``DatasetAdapter``: the interface every image dataset implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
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


class DatasetAdapter(Dataset[dict[str, Any]], ABC):
    """Lists image records for a split; this base loads and transforms them.

    To add a dataset, implement :meth:`load_records`, decorate the class with
    ``@register("dataset", "<name>")`` and add it to ``omni_vision.components.BUILTINS``.
    A subclass sets its own attributes before calling ``super().__init__``.
    """

    def __init__(self, split: str, image_size: Sequence[int], augment: bool) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        self.split = split
        self.transform = build_transform(image_size, augment=augment and split == "train")
        self.records = self.load_records()

    @abstractmethod
    def load_records(self) -> list[ImageRecord]:
        """Records of ``self.split``, in a stable order."""

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> dict[str, Any]:
        record = self.records[i]
        with Image.open(record.path) as img:
            image = self.transform(img.convert("RGB"))
        return {IMAGE: image, META: dict(record.meta)}
