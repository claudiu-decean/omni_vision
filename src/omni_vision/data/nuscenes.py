"""``nuscenes``: camera keyframes read straight from the nuScenes JSON tables (ADR-0003)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from omni_vision.core.errors import ConfigError, DatasetNotFoundError
from omni_vision.core.registry import register
from omni_vision.data.base import DatasetAdapter, ImageRecord

CAMERAS = (
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)


@register("dataset", "nuscenes")
class NuScenesDataset(DatasetAdapter):
    """One record per camera keyframe. The last ``val_scenes`` scenes by name are the val split,
    so no scene is in both splits."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        version: str = "v1.0-mini",
        cameras: Sequence[str] = CAMERAS,
        val_scenes: int = 2,
        image_size: Sequence[int] = (256, 448),
        augment: bool = False,
        seed: int = 0,
    ) -> None:
        unknown = sorted(set(cameras) - set(CAMERAS))
        if unknown or not cameras:
            raise ConfigError(
                f"data.cameras: unknown or empty ({', '.join(unknown) or 'no cameras'}). "
                f"Available: {', '.join(CAMERAS)}"
            )
        self.root, self.version = Path(root), version
        self.cameras, self.val_scenes = set(cameras), val_scenes
        super().__init__(self._list_records(split), split, image_size, augment)

    def _not_found(self, missing: Path) -> DatasetNotFoundError:
        return DatasetNotFoundError(
            f"nuScenes {self.version} not found: {missing} is missing. Expected layout:\n"
            f"  {self.root}/\n"
            f"    {self.version}/  scene.json, sample.json, sample_data.json, ...\n"
            f"    samples/CAM_FRONT/  *.jpg (one folder per camera)\n"
            "Run scripts/download_nuscenes_mini.sh, or set data.root or NUSCENES_ROOT."
        )

    def _table(self, name: str) -> list[dict[str, Any]]:
        path = self.root / self.version / f"{name}.json"
        if not path.is_file():
            raise self._not_found(path)
        rows: list[dict[str, Any]] = json.loads(path.read_text())
        return rows

    def _split_scenes(self, split: str) -> dict[str, dict[str, Any]]:
        scenes = sorted(self._table("scene"), key=lambda s: str(s["name"]))
        if not 0 < self.val_scenes < len(scenes):
            raise ConfigError(
                f"data.val_scenes must be between 1 and {len(scenes) - 1} "
                f"({self.version} has {len(scenes)} scenes), got {self.val_scenes}"
            )
        cut = len(scenes) - self.val_scenes
        chosen = scenes[:cut] if split == "train" else scenes[cut:]
        return {s["token"]: s for s in chosen}

    def _list_records(self, split: str) -> list[ImageRecord]:
        scenes = self._split_scenes(split)
        samples = {s["token"]: s for s in self._table("sample") if s["scene_token"] in scenes}
        channel = {s["token"]: s["channel"] for s in self._table("sensor")}
        camera = {c["token"]: channel[c["sensor_token"]] for c in self._table("calibrated_sensor")}

        found: list[tuple[tuple[str, int, str], ImageRecord]] = []
        for row in self._table("sample_data"):
            sample = samples.get(row["sample_token"])
            cam = camera[row["calibrated_sensor_token"]]
            if sample is None or not row["is_key_frame"] or cam not in self.cameras:
                continue
            scene = scenes[sample["scene_token"]]
            meta = {
                "sample_token": sample["token"],
                "camera": cam,
                "scene_token": scene["token"],
                "scene_description": scene["description"],
            }
            order = (str(scene["name"]), int(sample["timestamp"]), cam)
            found.append((order, ImageRecord(self.root / row["filename"], meta)))
        records = [r for _, r in sorted(found, key=lambda f: f[0])]
        if not records or not records[0].path.is_file():
            raise self._not_found(records[0].path if records else self.root / "samples")
        return records
