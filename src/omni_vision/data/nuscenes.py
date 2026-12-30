"""``nuscenes``: camera keyframes read straight from the nuScenes JSON tables (ADR-0003)."""

from __future__ import annotations

import json
import logging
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


SPLITS_FILE = Path(__file__).with_name("nuscenes_splits.json")
VAL_SPLITS = ("official", "last")
log = logging.getLogger(__name__)


def official_scenes(version: str) -> dict[str, set[str]]:
    """Scene names of the official ``train`` and ``val`` splits of a nuScenes version."""
    splits = json.loads(SPLITS_FILE.read_text())
    if version not in splits or version == "source":
        raise ConfigError(f"there is no official split with labels for nuScenes {version!r}")
    return {name: set(scenes) for name, scenes in splits[version].items()}


class NuScenesTables:
    """The JSON tables of one nuScenes version, and its train/val split by scene.

    ``val_split``: ``official`` uses the official nuScenes scenes; ``last`` uses the last
    ``val_scenes`` scenes by name for val. No scene is in both splits.
    """

    def __init__(self, root: str, version: str, val_split: str, val_scenes: int) -> None:
        if val_split not in VAL_SPLITS:
            raise ConfigError(
                f"data.val_split must be one of {', '.join(VAL_SPLITS)}, got {val_split!r}"
            )
        self.root, self.version = Path(root), version
        self.val_split, self.val_scenes = val_split, val_scenes

    def not_found(self, missing: Path) -> DatasetNotFoundError:
        return DatasetNotFoundError(
            f"nuScenes {self.version} not found: {missing} is missing. Expected layout:\n"
            f"  {self.root}/\n"
            f"    {self.version}/  scene.json, sample.json, sample_data.json, "
            "sample_annotation.json, ...\n"
            f"    samples/CAM_FRONT/  *.jpg (one folder per camera)\n"
            "Run scripts/download_nuscenes_mini.sh, or set data.root or NUSCENES_ROOT."
        )

    def table(self, name: str) -> list[dict[str, Any]]:
        path = self.root / self.version / f"{name}.json"
        if not path.is_file():
            raise self.not_found(path)
        rows: list[dict[str, Any]] = json.loads(path.read_text())
        return rows

    def scenes(self, split: str) -> dict[str, dict[str, Any]]:
        """Scenes of ``split`` by token, sorted by name."""
        scenes = sorted(self.table("scene"), key=lambda s: str(s["name"]))
        if self.val_split == "official":
            names = official_scenes(self.version)[split]
            chosen = [s for s in scenes if s["name"] in names]
            if not chosen:
                raise ConfigError(
                    f"none of the official {split} scenes are in {self.root / self.version}; "
                    "use data.val_split=last for other data"
                )
            if len(chosen) < len(names):
                missing = len(names) - len(chosen)
                log.warning(
                    "%d of the %d official %s scenes are missing", missing, len(names), split
                )
            return {s["token"]: s for s in chosen}
        if not 0 < self.val_scenes < len(scenes):
            raise ConfigError(
                f"data.val_scenes must be between 1 and {len(scenes) - 1} "
                f"({self.version} has {len(scenes)} scenes), got {self.val_scenes}"
            )
        cut = len(scenes) - self.val_scenes
        return {s["token"]: s for s in (scenes[:cut] if split == "train" else scenes[cut:])}


def check_cameras(cameras: Sequence[str]) -> None:
    unknown = sorted(set(cameras) - set(CAMERAS))
    if unknown or not cameras:
        raise ConfigError(
            f"data.cameras: unknown or empty ({', '.join(unknown) or 'no cameras'}). "
            f"Available: {', '.join(CAMERAS)}"
        )


@register("dataset", "nuscenes")
class NuScenesDataset(DatasetAdapter):
    """One record per camera keyframe."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        version: str = "v1.0-mini",
        cameras: Sequence[str] = CAMERAS,
        val_split: str = "last",
        val_scenes: int = 2,
        image_size: Sequence[int] = (256, 448),
        augment: bool = False,
        seed: int = 0,
    ) -> None:
        check_cameras(cameras)
        self.tables = NuScenesTables(root, version, val_split, val_scenes)
        self.cameras = set(cameras)
        super().__init__(self._list_records(split), split, image_size, augment)

    def _list_records(self, split: str) -> list[ImageRecord]:
        scenes = self.tables.scenes(split)
        samples = {s["token"]: s for s in self.tables.table("sample") if s["scene_token"] in scenes}
        channel = {s["token"]: s["channel"] for s in self.tables.table("sensor")}
        camera = {
            c["token"]: channel[c["sensor_token"]] for c in self.tables.table("calibrated_sensor")
        }

        found: list[tuple[tuple[str, int, str], ImageRecord]] = []
        for row in self.tables.table("sample_data"):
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
            found.append((order, ImageRecord(self.tables.root / row["filename"], meta)))
        records = [r for _, r in sorted(found, key=lambda f: f[0])]
        if not records or not records[0].path.is_file():
            raise self.tables.not_found(
                records[0].path if records else self.tables.root / "samples"
            )
        return records
