"""Read cached teacher targets during training; no teacher model is loaded (AC9.2)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from safetensors import safe_open
from torch import Tensor
from torch.utils.data import Dataset

from omni_vision.cache.manifest import MANIFEST, differences, identity, sample_id, shard_path
from omni_vision.config import active_teachers
from omni_vision.core.errors import TeacherCacheMismatchError
from omni_vision.core.types import META, teacher_key


class TeacherCache:
    """Targets by sample id. Files are opened on first use, separately in each loader worker."""

    def __init__(self, root: Path, manifest: Mapping[str, Any], teachers: list[str]) -> None:
        self.root, self.teachers = root, teachers
        self.index: dict[str, int] = manifest["index"]
        self.dims = {t: int(manifest["embed_dims"][t]) for t in teachers}
        self._files: dict[Path, Any] = {}

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_files": {}}  # open files cannot be sent to a worker

    def _file(self, path: Path) -> Any:
        if path not in self._files:
            self._files[path] = safe_open(path, framework="pt")
        return self._files[path]

    def targets(self, sid: str) -> dict[str, Tensor]:
        out = {}
        for teacher in self.teachers:
            file = self._file(shard_path(self.root, teacher, self.index[sid]))
            for kind in ("summary", "dense"):
                out[teacher_key(teacher, kind)] = file.get_tensor(f"{sid}/{kind}").float()
        return out


def open_cache(cfg: Mapping[str, Any]) -> TeacherCache:
    """The cache at ``teacher_provider.cache_dir``, checked against the resolved config."""
    cache_dir = cfg["teacher_provider"].get("cache_dir")
    how = (
        "Create it with `make cache-teachers`, using the training overrides and "
        "teacher_provider.cache_dir=<dir>."
    )
    if not cache_dir:
        raise TeacherCacheMismatchError(f"offline mode needs teacher_provider.cache_dir. {how}")
    path = Path(cache_dir) / MANIFEST
    if not path.is_file():
        raise TeacherCacheMismatchError(f"no complete teacher cache in {cache_dir}. {how}")
    if cfg["data"].get("augment"):
        raise TeacherCacheMismatchError(
            "data.augment=true does not work with cached teachers: the features belong to the "
            "un-augmented images. Set data.augment=false or teacher_provider.mode=online."
        )
    manifest = json.loads(path.read_text())
    diff = differences(manifest, identity(cfg))
    if diff:
        raise TeacherCacheMismatchError(
            f"the teacher cache in {cache_dir} does not match this config:\n  " + "\n  ".join(diff)
        )
    return TeacherCache(Path(cache_dir), manifest, active_teachers(cfg))


class WithTeacherTargets(Dataset[dict[str, Any]]):
    """Adds the cached targets to every sample of ``dataset``."""

    def __init__(self, dataset: Any, cache: TeacherCache) -> None:
        missing = [
            sid
            for i in range(len(dataset))
            if (sid := sample_id(dataset.meta(i))) not in cache.index
        ]
        if missing:
            raise TeacherCacheMismatchError(
                f"{len(missing)} of {len(dataset)} samples are not in the teacher cache, for "
                f"example {missing[0]}. Cache the same data.cameras and dataset."
            )
        self.dataset, self.cache = dataset, cache

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, i: int) -> dict[str, Any]:
        sample = self.dataset[i]
        return {**sample, **self.cache.targets(sample_id(sample[META]))}
