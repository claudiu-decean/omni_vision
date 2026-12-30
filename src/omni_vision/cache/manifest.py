"""What a cache was made from, so a stale or foreign cache is refused (AC9.3)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from omni_vision.config import active_teachers
from omni_vision.data.transforms import EVAL_TRANSFORM

FORMAT = 1
MANIFEST = "manifest.json"
# Per dataset, the config keys that decide what a sample id refers to. nuScenes tokens are
# globally unique, so its root may move; which samples are used is checked separately.
_DATASET_KEYS = {"nuscenes": ("version",), "image_folder": ("root",), "synthetic": ()}


def sample_id(meta: Mapping[str, Any]) -> str:
    return f"{meta['sample_token']}:{meta['camera']}"


def identity(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The parts of a resolved config that determine the cached features."""
    data = cfg["data"]
    size = [int(v) for v in data["image_size"]]
    dataset = {k: data[k] for k in ("name", *_DATASET_KEYS.get(data["name"], tuple(data)))}
    if data["name"] == "synthetic":
        dataset["seed"] = cfg["seed"]
    teachers = {
        k: {a: v for a, v in cfg["teachers"][k].items() if a != "load_text"}
        for k in active_teachers(cfg)
    }
    transform = json.dumps([EVAL_TRANSFORM, size])
    return {
        "format": FORMAT,
        "resolution": size,
        "transform_hash": hashlib.sha256(transform.encode()).hexdigest()[:16],
        "dataset": dataset,
        "teachers": teachers,
    }


def differences(cached: Mapping[str, Any], wanted: Mapping[str, Any]) -> list[str]:
    """One line per mismatch. A cache may hold more teachers than the config uses."""
    out = [
        f"{k}: cache has {cached.get(k)}, config needs {v}"
        for k, v in wanted.items()
        if k != "teachers" and cached.get(k) != v
    ]
    have = cached.get("teachers", {})
    for name, teacher in wanted["teachers"].items():
        if name not in have:
            out.append(f"teachers.{name}: not in the cache (it has: {', '.join(sorted(have))})")
        elif have[name] != teacher:
            out.append(f"teachers.{name}: cache has {have[name]}, config needs {teacher}")
    return out


def shard_path(root: Path, teacher: str, shard: int) -> Path:
    return root / teacher / f"shard-{shard:05d}.safetensors"
