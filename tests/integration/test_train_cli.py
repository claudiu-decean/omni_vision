import subprocess
import sys
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from omni_vision.cli.train import train
from omni_vision.config import compose

pytestmark = pytest.mark.integration


def test_cli_override_applied_and_snapshotted(
    tiny_overrides: list[str], tmp_path: Path
) -> None:  # TC6
    overrides = [
        *tiny_overrides,
        "+trainer.max_steps=1",
        "+trainer.limit_val_batches=0",
        "tasks.distill_siglip2.weight=0.5",
        "data.batch_size=2",
        f"output_dir={tmp_path}",
        "run_name=tc6",
    ]
    proc = subprocess.run(  # noqa: S603 - fixed argv, our own module
        [sys.executable, "-m", "omni_vision.cli.train", *overrides],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]

    (snapshot,) = tmp_path.glob("tc6/*/.hydra/config.yaml")
    snap = OmegaConf.load(snapshot)
    assert snap.tasks.distill_siglip2.weight == 0.5
    assert snap.data.batch_size == 2
    assert "tasks.distill_siglip2.weight=0.5" in (snapshot.parent / "overrides.yaml").read_text()

    (ckpt_path,) = snapshot.parent.parent.glob("checkpoints/*.ckpt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert ckpt["hyper_parameters"]["tasks"]["distill_siglip2"]["weight"] == 0.5
    assert ckpt["hyper_parameters"]["data"]["batch_size"] == 2


def test_removing_task_drops_head_and_loss_and_trains(
    tiny_overrides: list[str], tmp_path: Path
) -> None:  # TC7
    cfg = compose(
        [
            *tiny_overrides,
            "~tasks.distill_siglip2",
            "+trainer.max_steps=2",
            "+trainer.limit_val_batches=0",
        ]
    )
    module, trainer = train(cfg, out_dir=tmp_path)
    assert list(module.model.tasks) == ["distill_dinov3"]
    assert list(module.teachers) == ["dinov3"]
    assert trainer.global_step == 2
    logged = set(trainer.callback_metrics)
    assert "train/distill_dinov3/loss" in logged
    assert not any("siglip2" in k for k in logged)


def test_non_none_logger_points_to_followup(tiny_overrides: list[str], tmp_path: Path) -> None:
    from omni_vision.core.errors import ConfigError

    cfg = compose([*tiny_overrides, "logger=mlflow"])
    with pytest.raises(ConfigError, match="logger=none"):
        train(cfg, out_dir=tmp_path)
