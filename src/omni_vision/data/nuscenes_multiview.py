"""``nuscenes_multiview``: synchronized cameras, calibration, history and 3D boxes per keyframe."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from omni_vision.core.boxes import BOX_DIM, DETECTION_CLASSES, detection_label
from omni_vision.core.errors import ConfigError
from omni_vision.core.geometry import ego_to_image, invert_rigid, rigid_transform
from omni_vision.core.registry import register
from omni_vision.core.types import (
    BOXES_3D,
    EGO2IMG,
    EGO_MOTION,
    HISTORY_VALID,
    IMAGE,
    LABELS_3D,
    META,
)
from omni_vision.data.base import SPLITS
from omni_vision.data.nuscenes import CAMERAS, NuScenesTables, check_cameras
from omni_vision.data.transforms import build_multiview_transform, eval_image_matrix

LIDAR = "LIDAR_TOP"
MAX_VELOCITY_GAP = 1.5  # seconds between two annotations, as in nuscenes-devkit


def check_history(history: Any) -> list[int]:
    """Keyframe offsets, oldest first."""
    valid = isinstance(history, Sequence) and all(type(o) is int and o < 0 for o in history)
    if not valid or len(set(history)) < len(history):
        raise ConfigError(
            "data.history must list different negative whole numbers, such as [-1], "
            f"got {history!r}"
        )
    return sorted(history)


@dataclass(frozen=True)
class View:
    path: Path
    ego2img: Tensor  # to full-size pixels, from the ego frame at the frame's lidar time


@dataclass(frozen=True)
class Frame:
    """One keyframe. Its reference frame is the car at the time of its lidar scan."""

    sample_token: str
    scene_token: str
    global_from_ego: Tensor
    views: tuple[View, ...]
    boxes: Tensor
    labels: Tensor
    position: int  # in the scene


def _velocity(
    row: dict[str, Any], rows: dict[str, dict[str, Any]], seconds: dict[str, float]
) -> Tensor:
    """Global velocity from the neighbouring annotations, as ``NuScenes.box_velocity``."""
    first, last = rows.get(row["prev"], row), rows.get(row["next"], row)
    elapsed = seconds[last["sample_token"]] - seconds[first["sample_token"]]
    limit = MAX_VELOCITY_GAP * (2 if row["prev"] and row["next"] else 1)
    if not 0 < elapsed <= limit:
        return torch.full((3,), math.nan, dtype=torch.float64)
    ends = torch.tensor([first["translation"], last["translation"]], dtype=torch.float64)
    return (ends[1] - ends[0]) / elapsed


def _box(row: dict[str, Any], velocity: Tensor, ego_from_global: Tensor) -> Tensor:
    """A box in the ego frame. Its small pitch and roll there are dropped."""
    pose = ego_from_global @ rigid_transform(row["rotation"], row["translation"])
    yaw = torch.atan2(pose[1, 0], pose[0, 0])
    size = torch.tensor(row["size"], dtype=torch.float64)
    moved = ego_from_global[:3, :3] @ velocity
    return torch.cat([pose[:3, 3], size, yaw[None], moved[:2]]).float()


@register("dataset", "nuscenes_multiview")
class NuScenesMultiviewDataset(Dataset[dict[str, Any]]):
    """One sample per keyframe. ``history`` lists earlier keyframes as offsets, for example -1.

    Boxes are the ten detection classes in the current ego frame. As in the official evaluation,
    boxes without lidar and radar points are left out. A history frame before the start of the
    scene is a copy of the current frame, marked false in ``history_valid``. ``augment`` changes
    colors only, because moving pixels would break the calibration.
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        version: str = "v1.0-mini",
        cameras: Sequence[str] = CAMERAS,
        val_split: str = "official",
        val_scenes: int = 2,
        image_size: Sequence[int] = (448, 800),
        history: Sequence[int] = (-1,),
        augment: bool = False,
        seed: int = 0,
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        check_cameras(cameras)
        self.history = check_history(history)
        self.num_classes = len(DETECTION_CLASSES)
        self.cameras = tuple(cameras)
        self.size = (int(image_size[0]), int(image_size[1]))
        self._image_matrices: dict[tuple[int, int], Tensor] = {}
        self.transform = build_multiview_transform(self.size, augment=augment and split == "train")
        self.tables = NuScenesTables(root, version, val_split, val_scenes)
        self.frames = self._list_frames(split)

    def _list_frames(self, split: str) -> list[Frame]:
        table = self.tables.table
        scenes = self.tables.scenes(split)
        order = {token: i for i, token in enumerate(scenes)}
        samples = sorted(
            (s for s in table("sample") if s["scene_token"] in scenes),
            key=lambda s: (order[s["scene_token"]], int(s["timestamp"])),
        )
        wanted = {s["token"] for s in samples}
        channel = {s["token"]: str(s["channel"]) for s in table("sensor")}
        sensors = {c["token"]: c for c in table("calibrated_sensor")}
        data: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for row in table("sample_data"):
            if row["is_key_frame"] and row["sample_token"] in wanted:
                name = channel[sensors[row["calibrated_sensor_token"]]["sensor_token"]]
                if name == LIDAR or name in self.cameras:
                    data[row["sample_token"]][name] = row
        used = {row["ego_pose_token"] for rows in data.values() for row in rows.values()}
        poses = {
            p["token"]: rigid_transform(p["rotation"], p["translation"])
            for p in table("ego_pose")
            if p["token"] in used
        }
        annotations = self._annotations({s["token"]: int(s["timestamp"]) / 1e6 for s in samples})

        frames: list[Frame] = []
        for sample in samples:
            token, rows = sample["token"], data[sample["token"]]
            absent = [c for c in (LIDAR, *self.cameras) if c not in rows]
            if absent:
                raise ConfigError(f"nuScenes sample {token} has no keyframe of {absent}")
            reference = poses[rows[LIDAR]["ego_pose_token"]]
            views = []
            for camera in self.cameras:
                row = rows[camera]
                sensor = sensors[row["calibrated_sensor_token"]]
                matrix = ego_to_image(
                    intrinsics=sensor["camera_intrinsic"],
                    ego_from_camera=rigid_transform(sensor["rotation"], sensor["translation"]),
                    global_from_ego=poses[row["ego_pose_token"]],
                    global_from_reference=reference,
                    image=torch.eye(4, dtype=torch.float64),
                )
                views.append(View(self.tables.root / row["filename"], matrix))
            ego_from_global = invert_rigid(reference)
            found = annotations[token]
            boxes = [_box(row, velocity, ego_from_global) for _, row, velocity in found]
            same_scene = frames and frames[-1].scene_token == sample["scene_token"]
            frames.append(
                Frame(
                    sample_token=token,
                    scene_token=sample["scene_token"],
                    global_from_ego=reference,
                    views=tuple(views),
                    boxes=torch.stack(boxes) if boxes else torch.zeros(0, BOX_DIM),
                    labels=torch.tensor([label for label, _, _ in found], dtype=torch.long),
                    position=frames[-1].position + 1 if same_scene else 0,
                )
            )
        if not frames or not frames[0].views[0].path.is_file():
            missing = frames[0].views[0].path if frames else self.tables.root / "samples"
            raise self.tables.not_found(missing)
        return frames

    def _annotations(
        self, seconds: dict[str, float]
    ) -> dict[str, list[tuple[int, dict[str, Any], Tensor]]]:
        """Label, annotation row and global velocity of the boxes in each sample."""
        table = self.tables.table
        category = {c["token"]: str(c["name"]) for c in table("category")}
        labels = {
            i["token"]: detection_label(category[i["category_token"]]) for i in table("instance")
        }
        rows = {a["token"]: a for a in table("sample_annotation") if a["sample_token"] in seconds}
        found: dict[str, list[tuple[int, dict[str, Any], Tensor]]] = defaultdict(list)
        for row in rows.values():
            label = labels[row["instance_token"]]
            if label is not None and row["num_lidar_pts"] + row["num_radar_pts"] > 0:
                found[row["sample_token"]].append((label, row, _velocity(row, rows, seconds)))
        return found

    def __len__(self) -> int:
        return len(self.frames)

    def meta(self, i: int) -> dict[str, Any]:
        """A sample's metadata. ``global_from_ego`` places its boxes in the world."""
        frame = self.frames[i]
        return {
            "sample_token": frame.sample_token,
            "scene_token": frame.scene_token,
            "cameras": list(self.cameras),
            "global_from_ego": frame.global_from_ego.tolist(),
        }

    def _load(self, frame: Frame) -> tuple[Tensor, Tensor]:
        """Images ``[N, 3, H, W]`` and float32 ``ego2img`` ``[N, 4, 4]``."""
        images, matrices = [], []
        for view in frame.views:
            with Image.open(view.path) as img:
                images.append(self.transform(img.convert("RGB")))
                hw = (img.height, img.width)
                pixels = self._image_matrices.get(hw)
                if pixels is None:
                    pixels = eval_image_matrix(hw, self.size)
                    self._image_matrices[hw] = pixels
            matrices.append((pixels @ view.ego2img).float())
        return torch.stack(images), torch.stack(matrices)

    def __getitem__(self, i: int) -> dict[str, Any]:
        current = self.frames[i]
        loaded = self._load(current)
        images, matrices, motion, valid = [], [], [], []
        for offset in self.history:
            exists = current.position + offset >= 0
            frame = self.frames[i + offset] if exists else current
            image, matrix = self._load(frame) if exists else loaded
            images.append(image)
            matrices.append(matrix)
            motion.append((invert_rigid(frame.global_from_ego) @ current.global_from_ego).float())
            valid.append(exists)
        return {
            IMAGE: torch.stack([*images, loaded[0]]),
            EGO2IMG: torch.stack([*matrices, loaded[1]]),
            EGO_MOTION: torch.stack(motion) if motion else torch.zeros(0, 4, 4),
            HISTORY_VALID: torch.tensor(valid, dtype=torch.bool),
            BOXES_3D: current.boxes.clone(),
            LABELS_3D: current.labels.clone(),
            META: self.meta(i),
        }
