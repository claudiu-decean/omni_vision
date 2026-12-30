from pathlib import Path

import pytest

from omni_vision.config import compose
from omni_vision.training.trainer import checkpoint_callback
from omni_vision.utils.device import resolve_device, trainer_kwargs


@pytest.mark.parametrize("name", ["auto", "cpu", "cuda", "mps"])
def test_best_checkpoint_defaults_to_lowest_val_loss(name: str, tmp_path: Path) -> None:
    callback = checkpoint_callback(compose([f"trainer={name}"]).trainer, tmp_path)
    assert (callback.monitor, callback.mode) == ("val/loss", "min")


def test_best_checkpoint_metric_is_configurable_and_not_passed_to_lightning(tmp_path: Path) -> None:
    cfg = compose(["trainer=cpu", "trainer.monitor=val/nds", "trainer.monitor_mode=max"]).trainer
    callback = checkpoint_callback(cfg, tmp_path)
    assert (callback.monitor, callback.mode) == ("val/nds", "max")
    assert not {"monitor", "monitor_mode"} & set(trainer_kwargs(cfg, resolve_device(cfg)))


def test_monitor_null_keeps_the_latest_checkpoint(tmp_path: Path) -> None:
    cfg = compose(["trainer=cpu", "trainer.monitor=null"]).trainer
    assert checkpoint_callback(cfg, tmp_path).monitor is None
