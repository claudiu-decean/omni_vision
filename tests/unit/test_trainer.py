from pathlib import Path

import pytest
import torch
from lightning import Trainer

from omni_vision.cli.train import train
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


@pytest.mark.filterwarnings("ignore:Checkpoint directory .* is not empty:UserWarning")
@pytest.mark.parametrize(
    ("monitor", "extra"),
    [("val/loss", []), ("null", []), ("val/loss", ["+trainer.val_check_interval=0.5"])],
)
def test_last_checkpoint_follows_the_training(
    tiny_overrides: list[str], tmp_path: Path, monitor: str, extra: list[str]
) -> None:
    # The loss falls, so with `max` only the first epoch is the best one.
    settings = [*tiny_overrides, "trainer.monitor_mode=max", f"trainer.monitor={monitor}"]
    settings += extra
    folder = tmp_path / "run/checkpoints"
    resumed: list[str] = []
    for epochs in (3, 5):
        train(compose([*settings, f"trainer.max_epochs={epochs}", *resumed]), tmp_path / "run")
        last = torch.load(folder / "last.ckpt", weights_only=True)
        best = torch.load(folder / "best.ckpt", weights_only=True)
        assert last["epoch"] == epochs - 1
        assert best["epoch"] == (0 if monitor == "val/loss" else epochs - 1)
        assert sorted(p.name for p in folder.iterdir()) == ["best.ckpt", "last.ckpt"]
        resumed = [f"ckpt_path={folder / 'last.ckpt'}"]
    # Checkpoints from before BestAndLast can still be resumed.
    assert [k for k in last["callbacks"] if k.startswith("ModelCheckpoint{")]


def test_last_checkpoint_is_saved_once_per_validation(
    tiny_overrides: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved: list[tuple[str, int]] = []
    save = Trainer.save_checkpoint

    def spy(self: Trainer, filepath: str, weights_only: bool = False) -> None:
        saved.append((Path(filepath).name, self.global_step))
        save(self, filepath, weights_only)

    monkeypatch.setattr(Trainer, "save_checkpoint", spy)
    settings = ["trainer.max_epochs=1", "+trainer.val_check_interval=0.5"]
    train(compose([*tiny_overrides, *settings]), tmp_path)
    steps = [step for name, step in saved if name == "last.ckpt"]
    assert len(steps) == len(set(steps)) == 2
    assert min(steps) > 0  # not in the trial validation before the training
