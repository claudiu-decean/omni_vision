"""``OmniDataModule``: builds train/val datasets from ``cfg.data`` through the registry."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from lightning import LightningDataModule
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset

from omni_vision.cache.reader import TeacherCache, WithTeacherTargets
from omni_vision.components import build
from omni_vision.core.errors import ConfigError
from omni_vision.core.types import LIST_KEYS, Batch

LOADER_KEYS = ("batch_size", "val_batch_size", "num_workers")


def collate(samples: Sequence[Mapping[str, Any]]) -> Batch:
    """Stack tensors per key; keys in ``LIST_KEYS`` become lists with one entry per sample."""
    out: Batch = {}
    for key in samples[0]:
        values = [s[key] for s in samples]
        out[key] = values if key in LIST_KEYS else torch.stack(values)
    return out


class OmniDataModule(LightningDataModule):
    def __init__(
        self,
        cfg: Mapping[str, Any],
        seed: int = 0,
        batch_size: int | None = None,
        cache: TeacherCache | None = None,
    ) -> None:
        super().__init__()
        plain = OmegaConf.to_container(cfg, resolve=True) if isinstance(cfg, DictConfig) else cfg
        self.cfg: dict[str, Any] = dict(plain)  # type: ignore[arg-type]
        self.batch_size = int(batch_size or self.cfg.get("batch_size", 8))
        raw_val_bs = self.cfg.get("val_batch_size")
        default_val_bs = self.batch_size if raw_val_bs is None else raw_val_bs
        self.val_batch_size = int(batch_size if batch_size is not None else default_val_bs)
        self.num_workers = int(self.cfg.get("num_workers", 0))
        if self.batch_size < 1:
            raise ConfigError(f"data.batch_size must be >= 1, got {self.batch_size}")
        if self.val_batch_size < 1:
            raise ConfigError(f"data.val_batch_size must be >= 1, got {self.val_batch_size}")
        self.seed, self.cache = seed, cache
        self.datasets: dict[str, Dataset[Any]] = {}

    def _dataset(self, split: str) -> Dataset[Any]:
        ds_cfg = {k: v for k, v in self.cfg.items() if k not in LOADER_KEYS}
        ds: Dataset[Any] = build("dataset", ds_cfg, path="data", split=split, seed=self.seed)
        return ds if self.cache is None else WithTeacherTargets(ds, self.cache)

    def setup(self, stage: str | None = None) -> None:
        if not self.datasets:
            self.datasets = {split: self._dataset(split) for split in ("train", "val")}

    def loader(
        self, ds: Dataset[Any], shuffle: bool = False, batch_size: int | None = None
    ) -> DataLoader[Batch]:
        return DataLoader(
            ds,
            batch_size=self.batch_size if batch_size is None else batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            collate_fn=collate,
            persistent_workers=self.num_workers > 0,
            pin_memory=torch.cuda.is_available(),  # pinning only helps host-to-CUDA copies
            generator=torch.Generator().manual_seed(self.seed) if shuffle else None,
        )

    def train_dataloader(self) -> DataLoader[Batch]:
        return self.loader(self.datasets["train"], shuffle=True, batch_size=self.batch_size)

    def val_dataloader(self) -> DataLoader[Batch]:
        return self.loader(self.datasets["val"], batch_size=self.val_batch_size)
