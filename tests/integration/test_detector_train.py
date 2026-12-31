"""Train the detector of ``experiment=bevformer_v2``, made tiny, on synthetic cameras."""

import subprocess
import sys
from pathlib import Path
from typing import Any

import lightning as pl
import pytest
import torch

from omni_vision.cli.train import train
from omni_vision.config import compose, validate
from omni_vision.models.omni import build_model

pytestmark = pytest.mark.integration

RANGE = "[-24,-24,-3,24,24,5]"
TINY = [
    "experiment=bevformer_v2",
    "model.encoders.image.model_name=convnext_atto",
    "model.encoders.image.pretrained=false",
    "model.encoders.image.drop_path_rate=0.0",
    "model.neck.out_channels=32",
    "model.bev_encoder.out_channels=32",
    "model.bev_encoder.bev_size=[12,12]",
    f"model.bev_encoder.pc_range={RANGE}",
    "tasks.detect_3d.num_classes=3",
    "tasks.detect_3d.head.num_queries=12",
    "tasks.detect_3d.head.num_layers=2",
    "tasks.detect_3d.head.num_heads=4",
    "data=synthetic_multiview",
    "data.history=[]",
    "data.num_train=8",
    "data.num_val=4",
    "trainer=cpu",
    "trainer.log_every_n_steps=1",
    "+trainer.enable_progress_bar=false",
    "+trainer.enable_model_summary=false",
    "logger=none",
    "optim.warmup_steps=0",
]
BEVFORMER = [
    "model.bev_encoder.num_cameras=3",
    "model.bev_encoder.num_layers=1",
    "model.bev_encoder.num_heads=4",
]


class _Losses(pl.Callback):
    def __init__(self) -> None:
        self.values: list[float] = []

    def on_train_batch_end(self, trainer: pl.Trainer, *_: Any) -> None:
        self.values.append(float(trainer.callback_metrics["train/loss"]))


def _train(out: Path, *overrides: str) -> tuple[Any, pl.Trainer, list[float]]:
    losses = _Losses()
    module, trainer = train(compose([*TINY, *overrides]), out, callbacks=[losses])
    return module, trainer, losses.values


def test_detector_50_steps_loss_decreases(tmp_path: Path) -> None:  # TC37
    _, trainer, losses = _train(
        tmp_path,
        *BEVFORMER,
        "+trainer.max_steps=50",
        "trainer.max_epochs=-1",
        "+trainer.limit_val_batches=0",
        "+trainer.enable_checkpointing=false",
        "optim.lr=1e-3",
    )
    assert trainer.global_step == len(losses) == 50
    start, end = sum(losses[:5]) / 5, sum(losses[-5:]) / 5
    assert end < 0.8 * start, (start, end)


@pytest.mark.parametrize(("encoder", "settings"), [("bevformer_v2_small", BEVFORMER), ("ipm", [])])
def test_swapping_bev_encoder_in_config_trains(
    encoder: str, settings: list[str], tmp_path: Path
) -> None:  # TC14
    module, trainer, _ = _train(
        tmp_path,
        f"model/bev_encoder={encoder}",
        *settings,
        "data.num_train=4",
        "trainer.max_epochs=1",
    )
    assert module.cfg["model"]["bev_encoder"]["name"] == encoder.removesuffix("_small")
    assert trainer.global_step == 2
    assert {"val/loss", "val/detect_3d/center_distance"} <= set(trainer.callback_metrics)
    assert (tmp_path / "checkpoints" / "best.ckpt").is_file()


def test_the_detector_trains_on_several_processes(tmp_path: Path) -> None:
    """DDP stops if a trained parameter gets no gradient."""
    proc = subprocess.run(  # noqa: S603 - fixed argv, our own module
        [
            *(sys.executable, "-m", "omni_vision.cli.train", *TINY, *BEVFORMER),
            *("trainer.devices=2", "trainer.strategy=ddp", "+trainer.max_steps=3"),
            f"hydra.run.dir='{tmp_path}'",
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    ckpt = torch.load(tmp_path / "checkpoints/last.ckpt", map_location="cpu", weights_only=True)
    assert ckpt["global_step"] == 3


def test_the_experiment_is_a_detector_for_six_cameras() -> None:
    cfg = compose(["experiment=bevformer_v2", "model.encoders.image.pretrained=false"])
    validate(cfg)
    assert set(cfg.tasks) == {"detect_3d"}
    assert not cfg.teachers
    assert cfg.data.name == "nuscenes_multiview"
    encoder = cfg.model.bev_encoder
    assert encoder.camera_embedding is True
    assert encoder.num_cameras == len(cfg.data.cameras) == 6
    model = build_model(cfg.model, cfg.tasks, {})
    assert model.tasks["detect_3d"].num_classes == 10


def test_the_detector_settings_belong_together() -> None:
    cfg = compose(["experiment=bevformer_v2"])
    ipm = compose(["experiment=bevformer_v2", "model/bev_encoder=ipm"]).model.bev_encoder
    encoder, task = cfg.model.bev_encoder, cfg.tasks.detect_3d
    assert encoder.bev_size == ipm.bev_size == [50, 50]
    # Boxes are in the ego frame, whose origin is on the ground.
    assert encoder.pc_range == ipm.pc_range == [-51.2, -51.2, -3.0, 51.2, 51.2, 5.0]
    for weight in ("class_weight", "box_weight"):
        assert task.matcher[weight] == task[weight]
    distilled = compose(["experiment=poc_distill"]).model.encoders.image
    assert cfg.model.encoders.image.model_name == distilled.model_name
