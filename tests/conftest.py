"""Shared fixtures: a tiny, offline, CPU-only training config."""

from __future__ import annotations

import json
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


@pytest.fixture
def fake_nuscenes(tmp_path: Path) -> Path:
    """nuScenes tree: 3 scenes x 2 samples x 6 cameras, plus lidar and sweep rows (negatives)."""
    root = tmp_path / "nuscenes"
    channels = [*CAMERAS, "LIDAR_TOP"]
    tables: dict[str, list[dict[str, Any]]] = {
        "scene": [
            {"token": f"scene{s}", "name": f"scene-000{s}", "description": f"Rain, night {s}"}
            for s in (2, 0, 1)  # not sorted by name
        ],
        "sample": [
            {"token": f"s{s}k{k}", "scene_token": f"scene{s}", "timestamp": 10 * s + k}
            for s in range(3)
            for k in range(2)
        ],
        "sensor": [{"token": f"sensor-{c}", "channel": c} for c in channels],
        "calibrated_sensor": [
            {"token": f"calib-{c}", "sensor_token": f"sensor-{c}"} for c in channels
        ],
        "sample_data": [],
    }
    for sample in tables["sample"]:
        for c in channels:
            for key in (True, False):
                name = f"{'samples' if key else 'sweeps'}/{c}/{sample['token']}.jpg"
                tables["sample_data"].append(
                    {
                        "sample_token": sample["token"],
                        "calibrated_sensor_token": f"calib-{c}",
                        "is_key_frame": key,
                        "filename": name,
                    }
                )
                if key and c != "LIDAR_TOP":
                    (root / name).parent.mkdir(parents=True, exist_ok=True)
                    Image.new("RGB", (32, 18), (200, 100, 50)).save(root / name)
    (root / "v1.0-mini").mkdir()
    for table, rows in tables.items():
        (root / "v1.0-mini" / f"{table}.json").write_text(json.dumps(rows))
    return root
