"""Train the detector of ``experiment=bevformer_v2``, made tiny, on synthetic cameras."""

import json
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

import lightning as pl
import pytest
import torch

from omni_vision.cli.train import train
from omni_vision.components import build
from omni_vision.config import compose, validate
from omni_vision.core.boxes import DETECTION_CLASSES
from omni_vision.core.errors import ConfigError
from omni_vision.metrics.nuscenes import NuScenesDetection
from omni_vision.models.omni import build_model
from tests.unit.test_nuscenes_metric import REFERENCE, from_reference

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
    "tasks.perspective.num_classes=3",
    "tasks.detect_3d.head.num_queries=12",
    "tasks.detect_3d.head.num_layers=2",
    "tasks.detect_3d.head.num_heads=4",
    "data=synthetic_multiview",
    "data.history=[]",
    "data.num_train=8",
    "data.num_val=4",
    "trainer=cpu",
    "trainer.accumulate_grad_batches=1",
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
    assert {"val/loss", "val/detect_3d/NDS"} <= set(trainer.callback_metrics)
    assert (tmp_path / "checkpoints" / "best.ckpt").is_file()


def test_validation_logs_map_nds_tp_errors(tmp_path: Path) -> None:  # TC39
    small = ["data.num_train=2", "trainer.max_epochs=1"]
    _, trainer, _ = _train(tmp_path, *BEVFORMER, *small)
    logged = {k.removeprefix("val/detect_3d/") for k in trainer.callback_metrics}
    assert {"mAP", "NDS", "mATE", "mASE", "mAOE", "mAVE", "mAAE"} <= logged
    assert {f"AP_{name}" for name in DETECTION_CLASSES} <= logged


def test_best_checkpoint_has_highest_nds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # TC42
    scores = iter([0.9, 0.1, 0.5, 0.3])  # the first one belongs to the check before training
    samples = []

    def compute(self: NuScenesDetection) -> dict[str, torch.Tensor]:
        samples.append(len(self.targets))
        return {"NDS": torch.tensor(next(scores))}

    monkeypatch.setattr(NuScenesDetection, "compute", compute)
    small = ["data.num_train=2", "trainer.max_epochs=3"]
    _train(tmp_path, *BEVFORMER, *small)
    best, last = (
        torch.load(tmp_path / f"checkpoints/{name}.ckpt", weights_only=True)["epoch"]
        for name in ("best", "last")
    )
    assert (best, last) == (1, 2)
    assert samples == [4, 4, 4, 4]  # each epoch starts over


@pytest.mark.parametrize("monitor", ["val/detect_3d/nds", "detect_3d/NDS"])
def test_a_monitor_that_is_never_logged_stops_before_training(tmp_path: Path, monitor: str) -> None:
    with pytest.raises(ConfigError, match=rf"trainer\.monitor.*'{monitor}'.*NDS"):
        _train(tmp_path, *BEVFORMER, f"trainer.monitor={monitor}")


@pytest.mark.parametrize(
    "monitor", ["val/loss", "train/detect_3d/loss", "lr", "null", "step", "epoch"]
)
def test_other_monitors_can_be_used(tmp_path: Path, monitor: str) -> None:
    small = ["data.num_train=2", "trainer.max_epochs=1", "trainer.monitor_mode=min"]
    assert _train(tmp_path, *BEVFORMER, *small, f"trainer.monitor={monitor}")[1].global_step == 1


@pytest.mark.parametrize(
    "unused", ["+trainer.limit_val_batches=0", "+trainer.enable_checkpointing=false"]
)
def test_a_monitor_that_is_not_used_does_not_matter(tmp_path: Path, unused: str) -> None:
    small = ["data.num_train=2", "trainer.max_epochs=1", "trainer.monitor=NDS"]
    assert _train(tmp_path, *BEVFORMER, *small, unused)[1].global_step == 1


def _score(rank: int, folder: str) -> None:
    """One of two processes that share the reference samples. One sample has no detections."""
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{folder}/store",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),  # instead of waiting for each other for half an hour
    )
    samples = json.loads(REFERENCE.read_text())["samples"]
    metric: Any = build("metric", {"name": "nuscenes_detection"})
    for part in [samples[:15], samples[15:]][rank]:  # not the same number of batches
        metric.update(*([x] for x in from_reference(part)))
    values = {k: float(v) for k, v in metric.compute().items()}
    # A box in one process and a detection at the same place in the other do not match.
    car = {"boxes": torch.tensor([[5.0, 0, 0, 2, 4, 1, 0, 0, 0]]), "labels": torch.tensor([0])}
    none = {"boxes": torch.zeros(0, 9), "labels": torch.zeros(0, dtype=torch.long)}
    found, truth = (none, car) if rank == 0 else (car, none)
    metric = build("metric", {"name": "nuscenes_detection"})  # both count from 0 again
    metric.update([{**found, "scores": torch.ones(len(found["labels"]))}], [truth])
    values["apart"] = float(metric.compute()["AP_car"])
    Path(folder, f"{rank}.json").write_text(json.dumps(values))
    torch.distributed.destroy_process_group()


def test_two_processes_give_the_scores_of_all_samples(tmp_path: Path) -> None:
    start: Any = torch.multiprocessing
    start.spawn(_score, args=(str(tmp_path),), nprocs=2)
    expected = {**json.loads(REFERENCE.read_text())["expected"], "apart": 0.0}
    for rank in range(2):
        assert json.loads((tmp_path / f"{rank}.json").read_text()) == pytest.approx(expected)


def test_the_detector_trains_on_several_processes(tmp_path: Path) -> None:
    """DDP stops if a trained parameter gets no gradient. Here also with an earlier frame."""
    proc = subprocess.run(  # noqa: S603 - fixed argv, our own module
        [
            *(sys.executable, "-m", "omni_vision.cli.train", *TINY, *BEVFORMER),
            "data.history=[-1]",
            *("trainer.devices=2", "trainer.strategy=ddp", "trainer.max_epochs=1"),
            f"hydra.run.dir='{tmp_path}'",
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert "sync_dist" not in proc.stderr  # Lightning's warning about values of one process
    ckpt = torch.load(tmp_path / "checkpoints/last.ckpt", map_location="cpu", weights_only=True)
    assert ckpt["global_step"] == 2  # 8 samples, 2 processes with 2 each
    assert any(k.startswith("model.temporal.") for k in ckpt["state_dict"])


def test_removing_perspective_task_drops_head_and_loss(tmp_path: Path) -> None:  # TC18
    small = ["data.num_train=2", "trainer.max_epochs=1"]
    for changes, present in (([], True), (["~tasks.perspective"], False)):
        module, trainer, _ = _train(tmp_path / str(present), *BEVFORMER, *small, *changes)
        names = [*module.state_dict(), *trainer.callback_metrics]
        assert any("perspective" in name for name in names) is present


@pytest.mark.parametrize(
    ("older", "newer", "message"),
    [
        (["~tasks.perspective"], [], r"no weights for tasks\.perspective.*: ~tasks\.perspective"),
        ([], ["data.history=[-1]"], r"no weights for temporal.*: data\.history=\[\]"),
        (
            ["~tasks.perspective"],
            ["data.history=[-1]"],
            r"tasks\.perspective, temporal.*: ~tasks\.perspective data\.history=\[\]",
        ),
        (["data.history=[-1]"], ["data.history=[-2]"], r"data\.history=\[-1\].*has \[-2\]"),
        ([], ["model.loss_weighting=uncertainty"], r"no weights for model\.loss_weighting"),
        ([], ["~tasks.perspective"], r"trained with tasks\.perspective.*does not have"),
    ],
)
def test_resuming_with_another_model_says_what_differs(
    tmp_path: Path, older: list[str], newer: list[str], message: str
) -> None:
    run = [*BEVFORMER, "data.num_train=2", "trainer.max_epochs=1"]
    _train(tmp_path / "a", *run, *older)
    last = f"ckpt_path='{tmp_path}/a/checkpoints/last.ckpt'"
    with pytest.raises(ConfigError, match=message):
        _train(tmp_path / "b", *run, *newer, "trainer.max_epochs=2", last)


def test_a_frozen_encoder_with_perspective_supervision_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    small = ["data.num_train=2", "trainer.max_epochs=1"]
    _train(tmp_path, *BEVFORMER, *small, "freeze=[encoders.image]")
    assert "perspective supervision (tasks.perspective) cannot adapt it" in caplog.text


def test_the_experiment_is_a_detector_for_six_cameras() -> None:
    cfg = compose(["experiment=bevformer_v2", "model.encoders.image.pretrained=false"])
    validate(cfg)
    assert set(cfg.tasks) == {"detect_3d", "perspective"}
    assert not cfg.teachers
    assert cfg.data.name == "nuscenes_multiview"
    encoder = cfg.model.bev_encoder
    assert encoder.camera_embedding is True
    assert encoder.num_cameras == len(cfg.data.cameras) == 6
    assert cfg.model.temporal.history == cfg.data.history == [-1]
    model = build_model(cfg.model, cfg.tasks, {})
    assert model.tasks["detect_3d"].num_classes == 10


def test_the_detector_settings_belong_together() -> None:
    cfg = compose(["experiment=bevformer_v2"])
    ipm = compose(["experiment=bevformer_v2", "model/bev_encoder=ipm"]).model.bev_encoder
    encoder, task = cfg.model.bev_encoder, cfg.tasks.detect_3d
    assert encoder.bev_size == ipm.bev_size == [50, 50]
    # Boxes are in the ego frame, whose origin is on the ground.
    assert encoder.pc_range == ipm.pc_range == [-51.2, -51.2, -3.0, 51.2, 51.2, 5.0]
    # The learning rates are for 8 samples per step.
    assert cfg.trainer.accumulate_grad_batches * cfg.data.batch_size == 8
    for weight in ("class_weight", "box_weight"):
        assert task.matcher[weight] == task[weight]
    distilled = compose(["experiment=poc_distill"]).model.encoders.image
    assert cfg.model.encoders.image.model_name == distilled.model_name
