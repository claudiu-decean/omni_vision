"""Build the Lightning ``Trainer`` from ``cfg.trainer``.

The accelerator comes from the device layer (``omni_vision.utils.device``), the logger from
``omni_vision.training.loggers``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import lightning as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import Logger

from omni_vision.utils.device import DeviceChoice, trainer_kwargs


class BestAndLast(ModelCheckpoint):
    """Writes ``last.ckpt`` after every validation.

    Lightning writes it only when the best checkpoint improves, so resuming could lose many epochs.
    """

    @property
    def state_key(self) -> str:  # as before, so that older checkpoints can be resumed
        return super().state_key.replace(type(self).__qualname__, "ModelCheckpoint", 1)

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        super().on_train_epoch_end(trainer, pl_module)
        if self._should_save_on_train_epoch_end(trainer):  # the epoch ends after its validation
            self._save_latest(trainer)

    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        super().on_validation_end(trainer, pl_module)
        if not self._should_save_on_train_epoch_end(trainer):
            self._save_latest(trainer)

    def _save_latest(self, trainer: pl.Trainer) -> None:
        if not self._should_skip_saving_checkpoint(trainer):  # not saved in this step yet
            self._save_last_checkpoint(trainer, self._monitor_candidates(trainer))


def checkpoint_callback(trainer_cfg: Mapping[str, Any], out_dir: Path) -> ModelCheckpoint:
    """Save ``last.ckpt``, and ``best.ckpt`` by ``monitor`` (default: the lowest ``val/loss``).

    Without validation or with ``monitor: null``, both are the latest checkpoint.
    """
    monitor = trainer_cfg.get("monitor", "val/loss")
    if trainer_cfg.get("limit_val_batches") == 0:
        monitor = None
    return BestAndLast(
        dirpath=out_dir / "checkpoints",
        filename="best",
        monitor=monitor,
        mode=str(trainer_cfg.get("monitor_mode", "min")),
        save_top_k=1,
        save_last=True,
        auto_insert_metric_name=False,
    )


def build_trainer(
    trainer_cfg: Mapping[str, Any],
    logger: Logger | Literal[False],
    out_dir: Path,
    device: DeviceChoice,
    callbacks: Sequence[pl.Callback] = (),
) -> pl.Trainer:
    saver = [checkpoint_callback(trainer_cfg, out_dir)]
    if not trainer_cfg.get("enable_checkpointing", True):
        saver = []
    return pl.Trainer(
        logger=logger,
        callbacks=[*saver, *callbacks],
        default_root_dir=str(out_dir),
        **trainer_kwargs(trainer_cfg, device),
    )
