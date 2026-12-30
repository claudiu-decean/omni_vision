"""Shared fixtures: a tiny, offline, CPU-only training config."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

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
