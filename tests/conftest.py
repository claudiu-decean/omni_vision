"""Shared fixtures: a tiny, offline, CPU-only training config."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image

from omni_vision.cli.train import train
from omni_vision.config import compose

# Random-init ConvNeXt-atto student, two seeded tiny_vit teachers, synthetic 64x128 data,
# CPU trainer, no tracker, no warmup. Nothing is downloaded.
TINY_OVERRIDES: tuple[str, ...] = (
    "model.encoders.image.model_name=convnext_atto",
    "model.encoders.image.pretrained=false",
    "model.encoders.image.drop_path_rate=0.0",
    "model.neck.out_channels=32",
    "teachers@teachers.dinov3=tiny_vit",
    "teachers@teachers.siglip2=tiny_vit",
    "teachers.siglip2.seed=1",
    "tasks.distill_dinov3.hidden_dim=32",
    "tasks.distill_siglip2.hidden_dim=32",
    "data=synthetic",
    "data.image_size=[64,128]",
    "data.num_train=16",
    "data.num_val=4",
    "trainer=cpu",
    "trainer.log_every_n_steps=1",
    "+trainer.enable_progress_bar=false",
    "+trainer.enable_model_summary=false",
    "logger=none",
    "optim.warmup_steps=0",
)


@pytest.fixture
def tiny_overrides() -> list[str]:
    return list(TINY_OVERRIDES)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip tests marked ``mps`` on machines without an Apple GPU."""
    if torch.backends.mps.is_available():
        return
    skip = pytest.mark.skip(reason="needs Apple MPS")
    for item in items:
        if "mps" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def tiny_ckpt(tmp_path: Path) -> Path:
    """A checkpoint of the tiny config, written by Lightning after one training step."""
    cfg = compose([*TINY_OVERRIDES, "+trainer.max_steps=1", "+trainer.limit_val_batches=0"])
    _, trainer = train(cfg, tmp_path / "run")
    path = tmp_path / "tiny.ckpt"
    trainer.save_checkpoint(path)
    return path


CAMERAS = [f"CAM_{p}" for p in ("FRONT", "FRONT_LEFT", "FRONT_RIGHT")] + [
    f"CAM_{p}" for p in ("BACK", "BACK_LEFT", "BACK_RIGHT")
]


def _camera_rotation(yaw: float) -> list[float]:
    """Scalar-first quaternion of a camera that looks along ``yaw`` in the ego frame."""
    c, s = math.cos(yaw / 2) / 2, math.sin(yaw / 2) / 2
    return [c + s, -c - s, c - s, s - c]  # yaw * (0.5, -0.5, 0.5, -0.5)


@pytest.fixture
def fake_nuscenes(tmp_path: Path) -> Path:
    """nuScenes tree: 3 scenes x 2 samples x 6 cameras, plus lidar and sweep rows (negatives).

    The car drives 5 m per keyframe along global x. Cameras fire 0.5 m (first keyframe) or 1 m
    (second) later than the lidar, and look 60 degrees apart. Each image has its own color, and a
    white patch on the left. Each sample has a moving car 20 m ahead, a cone without lidar or
    radar points, and an animal, which is not a detection class.
    """
    root = tmp_path / "nuscenes"
    channels = [*CAMERAS, "LIDAR_TOP"]
    tables: dict[str, list[dict[str, Any]]] = {
        "scene": [
            {"token": f"scene{s}", "name": f"scene-000{s}", "description": f"Rain, night {s}"}
            for s in (2, 0, 1)  # not sorted by name
        ],
        "sample": [
            {
                "token": f"s{s}k{k}",
                "scene_token": f"scene{s}",
                "timestamp": 100_000_000 * s + 500_000 * k,
            }
            for s in range(3)
            for k in range(2)
        ],
        "sensor": [{"token": f"sensor-{c}", "channel": c} for c in channels],
        "calibrated_sensor": [
            {
                "token": f"calib-{c}",
                "sensor_token": f"sensor-{c}",
                "translation": [1.0, 0.0, 1.5],
                "rotation": _camera_rotation(-math.pi / 3 * i),
                "camera_intrinsic": []
                if c == "LIDAR_TOP"
                else [[20.0, 0.0, 15.5], [0.0, 20.0, 8.5], [0.0, 0.0, 1.0]],
            }
            for i, c in enumerate(channels)
        ],
        "sample_data": [],
        "ego_pose": [],
        "category": [
            {"token": "cat-car", "name": "vehicle.car"},
            {"token": "cat-cone", "name": "movable_object.trafficcone"},
            {"token": "cat-animal", "name": "animal"},
        ],
        "instance": [
            {"token": f"{kind}-{s}", "category_token": f"cat-{kind}"}
            for s in range(3)
            for kind in ("car", "cone", "animal")
        ],
        "sample_annotation": [],
    }
    for sample in tables["sample"]:
        s, k = int(sample["token"][1]), int(sample["token"][3])
        for kind, points in (("car", 9), ("cone", 0), ("animal", 5)):
            token = f"ann-{kind}-{s}"
            tables["sample_annotation"].append(
                {
                    "token": f"{token}-{k}",
                    "sample_token": sample["token"],
                    "instance_token": f"{kind}-{s}",
                    # 20 m ahead of the lidar pose; the car also moves 1 m to the left
                    "translation": [600.0 + 5 * k + 20.0, 1600.0 + k, 1.0],
                    "size": [2.0, 4.0, 1.5],
                    "rotation": [math.cos(math.pi / 8), 0.0, 0.0, math.sin(math.pi / 8)],
                    "prev": f"{token}-0" if k == 1 else "",
                    "next": f"{token}-1" if k == 0 and s != 2 else "",  # broken track in scene 2
                    "num_lidar_pts": points,
                    "num_radar_pts": 0,
                }
            )
        for c in channels:
            for key in (True, False):
                name = f"{'samples' if key else 'sweeps'}/{c}/{sample['token']}.jpg"
                pose = f"pose-{name}"
                late = 0.0 if c == "LIDAR_TOP" else 0.5 + 0.5 * k
                tables["ego_pose"].append(
                    {
                        "token": pose,
                        "translation": [600.0 + 5 * k + late, 1600.0, 0.0],
                        "rotation": [1.0, 0.0, 0.0, 0.0],
                    }
                )
                tables["sample_data"].append(
                    {
                        "sample_token": sample["token"],
                        "calibrated_sensor_token": f"calib-{c}",
                        "is_key_frame": key,
                        "ego_pose_token": pose,
                        "filename": name,
                    }
                )
                if key and c != "LIDAR_TOP":
                    (root / name).parent.mkdir(parents=True, exist_ok=True)
                    image = Image.new("RGB", (32, 18), (40 + 40 * s, 40 + 80 * k, 50))
                    image.paste((255, 255, 255), (2, 5, 10, 13))
                    image.save(root / name)
    (root / "v1.0-mini").mkdir()
    for table, rows in tables.items():
        (root / "v1.0-mini" / f"{table}.json").write_text(json.dumps(rows))
    return root
