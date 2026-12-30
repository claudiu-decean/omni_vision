import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import lightning as pl
import pytest
import torch
from omegaconf import OmegaConf
from torch import Tensor, nn

from omni_vision.cli.train import train
from omni_vision.config import compose
from omni_vision.core.errors import ConfigError
from omni_vision.core.registry import REGISTRY
from omni_vision.core.types import Batch, Features, TaskOutput, TeacherOutput
from omni_vision.data.datamodule import OmniDataModule
from omni_vision.tasks.base import Task
from omni_vision.training.module import OmniLightningModule, mem_gb
from omni_vision.training.optim import warmup_cosine


def _cfg(overrides: list[str], *extra: str) -> dict[str, Any]:
    plain = OmegaConf.to_container(compose([*overrides, *extra]), resolve=True)
    assert isinstance(plain, dict)
    return plain  # type: ignore[return-value]


def _batch(cfg: dict[str, Any]) -> dict[str, Any]:
    dm = OmniDataModule(cfg["data"], seed=0)
    dm.setup()
    batch: dict[str, Any] = next(iter(dm.train_dataloader()))
    return batch


def _fit(
    module: OmniLightningModule, cfg: dict[str, Any], tmp_path: Path, steps: int
) -> pl.Trainer:
    trainer = pl.Trainer(
        accelerator="cpu",
        max_steps=steps,
        limit_val_batches=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        log_every_n_steps=1,
        default_root_dir=tmp_path,
    )
    trainer.fit(module, datamodule=OmniDataModule(cfg["data"], seed=0))
    return trainer


def test_only_active_teachers_are_built(tiny_overrides: list[str]) -> None:
    m = OmniLightningModule(_cfg(tiny_overrides, "~tasks.distill_siglip2"))
    assert list(m.teachers) == ["dinov3"]
    assert list(m.model.tasks) == ["distill_dinov3"]


def test_teachers_frozen_no_grad_unchanged_after_step(
    tiny_overrides: list[str], tmp_path: Path
) -> None:  # TC14
    cfg = _cfg(tiny_overrides)
    m = OmniLightningModule(cfg)
    teacher_before = {k: v.clone() for k, v in m.teachers.state_dict().items()}
    student_before = {k: v.clone() for k, v in m.model.state_dict().items()}
    _fit(m, cfg, tmp_path, steps=2)
    for k, v in m.teachers.state_dict().items():
        assert torch.equal(v, teacher_before[k]), k
    assert all(p.grad is None for p in m.teachers.parameters())
    assert all(not t.training for t in m.teachers.values())
    changed = [k for k, v in m.model.state_dict().items() if not torch.equal(v, student_before[k])]
    assert any(k.startswith("encoders.image") for k in changed)
    assert any(k.startswith("tasks.distill_dinov3.summary_adaptor") for k in changed)


def test_total_loss_is_weighted_sum_and_components_logged(
    tiny_overrides: list[str], tmp_path: Path
) -> None:  # TC16
    cfg = _cfg(tiny_overrides, "tasks.distill_siglip2.weight=0.25")
    m = OmniLightningModule(cfg)
    total, logs = m.compute_losses(_batch(cfg), "train")
    expected = logs["train/distill_dinov3/loss"] + 0.25 * logs["train/distill_siglip2/loss"]
    torch.testing.assert_close(total.detach(), expected)
    torch.testing.assert_close(logs["train/loss"], expected)

    trainer = _fit(m, cfg, tmp_path, steps=1)
    logged = set(trainer.callback_metrics)
    for task in ("distill_dinov3", "distill_siglip2"):
        for comp in ("loss", "summary_cos", "summary_l1", "dense_cos"):
            assert f"train/{task}/{comp}" in logged
    assert {"train/loss", "lr"} <= logged


def test_same_seed_same_first_step_loss_cpu(tiny_overrides: list[str]) -> None:  # TC57
    def first_loss(seed: int) -> float:
        pl.seed_everything(seed, verbose=False)
        cfg = _cfg(tiny_overrides)
        return OmniLightningModule(cfg).compute_losses(_batch(cfg), "train")[0].item()

    assert first_loss(7) == first_loss(7)
    assert first_loss(7) != first_loss(8)


def test_validation_logs_agreement_metrics(tiny_overrides: list[str], tmp_path: Path) -> None:
    cfg = _cfg(tiny_overrides)
    trainer = pl.Trainer(
        accelerator="cpu",
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
    )
    trainer.validate(OmniLightningModule(cfg), datamodule=OmniDataModule(cfg["data"], seed=0))
    logged = set(trainer.callback_metrics)
    assert {"val/loss", "val/distill_dinov3/summary_cos_sim"} <= logged
    assert "val/distill_siglip2/dense_cos_sim" in logged


def test_checkpoint_excludes_teacher_weights(tiny_overrides: list[str]) -> None:
    m = OmniLightningModule(_cfg(tiny_overrides))
    ckpt: dict[str, Any] = {"state_dict": m.state_dict()}
    m.on_save_checkpoint(ckpt)
    assert ckpt["state_dict"]
    assert not any(k.startswith("teachers.") for k in ckpt["state_dict"])
    assert m.strict_loading is False


def test_optimizer_param_groups_and_schedule(tiny_overrides: list[str]) -> None:
    m = OmniLightningModule(_cfg(tiny_overrides, "optim.lr=1e-3", "optim.backbone_lr=1e-4"))
    groups = m.param_groups()
    assert [g["lr"] for g in groups] == [1e-4, 1e-3]
    backbone = {id(p) for p in m.model.encoders["image"].parameters()}
    assert {id(p) for p in groups[0]["params"]} == backbone
    assert not any(id(p) in backbone for p in groups[1]["params"])
    teacher = {id(p) for p in m.teachers.parameters()}
    assert not any(id(p) in teacher for g in groups for p in g["params"])


def test_unknown_optimizer_rejected(tiny_overrides: list[str]) -> None:
    with pytest.raises(ConfigError, match="adamw"):
        OmniLightningModule(_cfg(tiny_overrides, "optim.name=sgd")).build_optimizer(total_steps=10)


def test_task_without_teacher_rejected(tiny_overrides: list[str]) -> None:
    cfg = _cfg(tiny_overrides)
    m = OmniLightningModule(cfg)
    del m.model.tasks["distill_dinov3"].teacher
    with pytest.raises(ConfigError, match="distill_dinov3"):
        m.compute_losses(_batch(cfg), "train")


def test_warmup_cosine_schedule() -> None:
    assert warmup_cosine(0, warmup=10, total=110, min_ratio=0.1) == pytest.approx(0.1)
    assert warmup_cosine(10, warmup=10, total=110, min_ratio=0.1) == pytest.approx(1.0)
    assert warmup_cosine(60, warmup=10, total=110, min_ratio=0.1) == pytest.approx(0.55)
    assert warmup_cosine(110, warmup=10, total=110, min_ratio=0.1) == pytest.approx(0.1)
    assert warmup_cosine(500, warmup=0, total=110, min_ratio=0.0) == pytest.approx(0.0)
    assert math.isfinite(warmup_cosine(0, warmup=0, total=0, min_ratio=0.0))


def test_mem_gb_by_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 2e9)
    monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda: 3e9)
    assert mem_gb(torch.device("cuda")) == pytest.approx(2.0)
    assert mem_gb(torch.device("mps")) == pytest.approx(3.0)
    assert mem_gb(torch.device("cpu")) is None


def test_poc_first_step_loss_unchanged(tiny_overrides: list[str]) -> None:  # TC26
    """Values recorded at 075947f: changes for the detector must not alter distillation."""
    cfg = _cfg(tiny_overrides)
    pl.seed_everything(42, verbose=False)
    _, logs = OmniLightningModule(cfg).compute_losses(_batch(cfg), "train")
    assert float(logs["train/loss"]) == pytest.approx(4.639592, rel=1e-3)
    assert float(logs["train/distill_dinov3/dense_cos"]) == pytest.approx(1.027842, rel=1e-3)
    assert float(logs["train/distill_siglip2/summary_l1"]) == pytest.approx(0.386777, rel=1e-3)


class MeanTask(Task):
    """A task without a teacher: its target comes from the batch."""

    def __init__(self, **_: Any) -> None:
        super().__init__("mean", ("image",))
        self.scale = nn.Parameter(torch.zeros(()))

    def forward(self, f: Features) -> TaskOutput:
        return {"mean": self.scale * f.summary.mean(dim=1)}

    def targets(self, batch: Batch, teachers: Mapping[str, TeacherOutput]) -> Tensor:
        target: Tensor = batch["image"].mean(dim=(1, 2, 3))
        return target

    def loss(self, out: TaskOutput, target: Tensor) -> dict[str, Tensor]:
        return {"loss": (out["mean"] - target).square().mean()}

    def metrics(self, out: TaskOutput, target: Tensor) -> dict[str, Tensor]:
        return {}


def test_task_without_teacher_trains_next_to_distillation(
    tiny_overrides: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(REGISTRY._items["task"], "mean", MeanTask)
    extra = ["+tasks.mean.name=mean", "~tasks.distill_siglip2", "pca_images=1"]
    cfg = compose([*tiny_overrides, *extra, "trainer.max_epochs=1"])
    _, trainer = train(cfg, tmp_path)
    assert trainer.callback_metrics["val/mean/loss"] >= 0
    assert [p.name for p in (tmp_path / "pca").iterdir()] == ["epoch000-distill_dinov3.png"]


def test_task_without_teacher_must_define_targets() -> None:
    with pytest.raises(ConfigError, match=r"tasks\.boxes has no teacher"):
        Task("boxes", ("image",)).targets({}, {})
