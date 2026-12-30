"""``OmniDataModule``: builds train/val datasets from ``cfg.data`` through the registry."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from lightning import LightningDataModule
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset

import omni_vision.data.synthetic  # noqa: F401 - registers the built-in dataset
from omni_vision.core.errors import ConfigError
from omni_vision.core.registry import build
from omni_vision.core.types import META, Batch

_LOADER_KEYS = ("batch_size", "num_workers")


def collate(samples: Sequence[Mapping[str, Any]]) -> Batch:
    """Stack tensors per key; ``meta`` becomes a list of per-sample dicts."""
    out: Batch = {}
    for key in samples[0]:
        values = [s[key] for s in samples]
        out[key] = values if key == META else torch.stack(values)
    return out


class OmniDataModule(LightningDataModule):
    def __init__(
        self, cfg: Mapping[str, Any], seed: int = 0, batch_size: int | None = None
    ) -> None:
        super().__init__()
        plain = OmegaConf.to_container(cfg, resolve=True) if isinstance(cfg, DictConfig) else cfg
        self.cfg: dict[str, Any] = dict(plain)  # type: ignore[arg-type]
        self.batch_size = int(batch_size or self.cfg.get("batch_size", 8))
        self.num_workers = int(self.cfg.get("num_workers", 0))
        if self.batch_size < 1:
            raise ConfigError(f"data.batch_size must be >= 1, got {self.batch_size}")
        self.seed = seed
        self.train_set: Dataset[Any] | None = None
        self.val_set: Dataset[Any] | None = None

    def _dataset(self, split: str) -> Dataset[Any]:
        ds_cfg = {k: v for k, v in self.cfg.items() if k not in _LOADER_KEYS}
        ds: Dataset[Any] = build("dataset", ds_cfg, path="data", split=split, seed=self.seed)
        return ds

    def setup(self, stage: str | None = None) -> None:
        if self.train_set is None:
            self.train_set, self.val_set = self._dataset("train"), self._dataset("val")

    def _loader(self, ds: Dataset[Any] | None, shuffle: bool) -> DataLoader[Batch]:
        assert ds is not None, "call setup() first"  # noqa: S101 - Lightning calls setup
        return DataLoader(
            ds,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            collate_fn=collate,
            persistent_workers=self.num_workers > 0,
            pin_memory=torch.cuda.is_available(),  # pinning only helps host-to-CUDA copies
            generator=torch.Generator().manual_seed(self.seed) if shuffle else None,
        )

    def train_dataloader(self) -> DataLoader[Batch]:
        return self._loader(self.train_set, shuffle=True)

    def val_dataloader(self) -> DataLoader[Batch]:
        return self._loader(self.val_set, shuffle=False)
