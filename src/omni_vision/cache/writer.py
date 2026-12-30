"""Run the teachers once over a dataset and store their outputs as fp16 safetensors (AC9.1)."""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import torch
from safetensors.torch import save_file
from torch import Tensor
from torch.utils.data import ConcatDataset

from omni_vision.cache.manifest import MANIFEST, identity, sample_id, shard_path
from omni_vision.components import build_teachers
from omni_vision.config import active_teachers
from omni_vision.core.errors import ConfigError
from omni_vision.core.types import IMAGE, META
from omni_vision.data.datamodule import OmniDataModule
from omni_vision.teachers.base import Teacher, TeacherProvider

log = logging.getLogger("omni_vision.cache")


def _to_fp16(x: Tensor, what: str) -> Tensor:
    half = x.half().cpu()
    if not half.isfinite().all():
        raise FloatingPointError(f"{what} does not fit in fp16 (largest value {x.abs().max():.3g})")
    return half


def _check_space(root: Path, batch: Mapping[str, Mapping[str, Tensor]], total: int) -> None:
    n = next(iter(batch.values()))["summary"].shape[0]
    per_sample = sum(2 * t.numel() for out in batch.values() for t in out.values()) / n
    need, free = per_sample * total, shutil.disk_usage(root).free
    log.info("caching %d samples: about %.1f GB in %s", total, need / 1e9, root)
    if need > 0.95 * free:
        raise ConfigError(f"the cache needs {need / 1e9:.1f} GB; {root} has {free / 1e9:.1f} GB")


class _Shards:
    """Buffers samples and writes one file per teacher for every ``size`` of them."""

    def __init__(self, root: Path, teachers: list[str], size: int) -> None:
        self.root, self.size, self.shard = root, size, 0
        self.buffer: dict[str, dict[str, Tensor]] = {t: {} for t in teachers}
        self.index: dict[str, int] = {}
        self.pending = 0

    def add(self, sid: str, outputs: Mapping[str, Mapping[str, Tensor]]) -> None:
        if sid in self.index:
            raise ConfigError(f"sample id {sid} appears twice in the dataset")
        for teacher, out in outputs.items():
            for kind, value in out.items():
                self.buffer[teacher][f"{sid}/{kind}"] = value.contiguous().clone()
        self.index[sid] = self.shard
        self.pending += 1
        if self.pending == self.size:
            self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        for teacher, tensors in self.buffer.items():
            path = shard_path(self.root, teacher, self.shard)
            path.parent.mkdir(parents=True, exist_ok=True)
            save_file(tensors, path)
            tensors.clear()
        self.shard, self.pending = self.shard + 1, 0


@torch.no_grad()
def write_cache(
    cfg: Mapping[str, Any], root: Path, device: torch.device, shard_size: int = 256
) -> Path:
    """Cache every train and val sample of ``cfg.data`` without augmentation.

    The manifest is written last, so an interrupted cache is never used.
    """
    if (root / MANIFEST).exists():
        raise ConfigError(f"{root} already holds a cache; delete it or choose another cache_dir")
    root.mkdir(parents=True, exist_ok=True)
    names = active_teachers(cfg)
    teachers = build_teachers(cfg["teachers"], only=names).to(device)
    provider = TeacherProvider(teachers)

    data = OmniDataModule({**cfg["data"], "augment": False}, seed=int(cfg["seed"]))
    data.setup()
    samples: ConcatDataset[Any] = ConcatDataset([data.datasets["train"], data.datasets["val"]])
    shards = _Shards(root, names, shard_size)
    for i, batch in enumerate(data.loader(samples)):
        raw = provider({IMAGE: batch[IMAGE].to(device)})
        out = {
            t: {k: _to_fp16(v, f"teachers.{t} {k}") for k, v in o.items()} for t, o in raw.items()
        }
        if i == 0:
            _check_space(root, out, len(samples))
        for j, meta in enumerate(batch[META]):
            shards.add(
                sample_id(meta), {t: {k: v[j] for k, v in o.items()} for t, o in out.items()}
            )
        if i % 20 == 0:
            log.info("cached %d of %d samples", len(shards.index), len(samples))
    shards.flush()
    manifest = {
        **identity(cfg),
        "embed_dims": {t: cast(Teacher, m).embed_dim for t, m in teachers.items()},
        "index": shards.index,
    }
    (root / MANIFEST).write_text(json.dumps(manifest))
    log.info("wrote %d samples to %s", len(shards.index), root)
    return root
