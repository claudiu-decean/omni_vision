from pathlib import Path
from typing import Any

import lightning as pl
import pytest

from omni_vision.cli.train import train
from omni_vision.config import compose

pytestmark = pytest.mark.integration


class _LossRecorder(pl.Callback):
    def __init__(self) -> None:
        self.losses: list[float] = []

    def on_train_batch_end(self, trainer: pl.Trainer, *_: Any) -> None:
        self.losses.append(float(trainer.callback_metrics["train/loss"]))


def test_50_steps_cpu_synthetic_loss_decreases(
    tiny_overrides: list[str], tmp_path: Path
) -> None:  # TC19
    cfg = compose(
        [
            *tiny_overrides,
            "+trainer.max_steps=50",
            "+trainer.limit_val_batches=0",
            "trainer.max_epochs=-1",
            "data.batch_size=4",
            "+trainer.enable_checkpointing=false",
        ]
    )
    recorder = _LossRecorder()
    _, trainer = train(cfg, out_dir=tmp_path, callbacks=[recorder])
    assert trainer.global_step == 50
    assert len(recorder.losses) == 50
    start = sum(recorder.losses[:5]) / 5
    end = sum(recorder.losses[-5:]) / 5
    assert end < start, (start, end)
