"""Exponential moving average (EMA) of the student's weights (design D12)."""

from __future__ import annotations

from typing import Any

import lightning as pl
import torch
from torch import Tensor, nn

from omni_vision.core.errors import ConfigError
from omni_vision.training.checkpoint import EMA_WEIGHTS


class StudentEMA(pl.Callback):
    """Averages ``module.model`` only; the frozen teachers are not copied.

    Validation runs on the averaged weights, so the best checkpoint is chosen on them.
    Checkpoints hold both: the raw weights to resume from, and the average under ``ema``.
    """

    def __init__(self, decay: float) -> None:
        if not 0 < decay < 1:
            raise ConfigError(f"ema_decay must be between 0 and 1, got {decay}")
        self.decay = decay
        self.shadow: dict[str, Tensor] = {}
        self._raw: dict[str, Tensor] = {}
        self._step = 0

    @staticmethod
    def _student(module: pl.LightningModule) -> nn.Module:
        student = module.model
        assert isinstance(student, nn.Module)  # noqa: S101 - narrows Lightning's loose type
        return student

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        weights = self._student(pl_module).state_dict()
        source = self.shadow or weights  # filled already when resuming
        self.shadow = {k: source[k].detach().to(v.device, copy=True) for k, v in weights.items()}
        self._step = trainer.global_step

    @torch.no_grad()
    def on_train_batch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, *_: Any
    ) -> None:
        if trainer.global_step == self._step:  # still accumulating gradients
            return
        self._step = trainer.global_step
        # A lower decay in the first steps, so the random start is forgotten quickly.
        decay = min(self.decay, (1 + self._step) / (10 + self._step))
        for k, v in self._student(pl_module).state_dict().items():
            if v.is_floating_point():
                self.shadow[k].lerp_(v, 1 - decay)
            else:
                self.shadow[k].copy_(v)

    def on_validation_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if self.shadow:
            student = self._student(pl_module)
            self._raw = {k: v.clone() for k, v in student.state_dict().items()}
            student.load_state_dict(self.shadow)

    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if self._raw:  # before ModelCheckpoint saves: Lightning runs checkpoint callbacks last
            self._student(pl_module).load_state_dict(self._raw)
            self._raw = {}

    def on_save_checkpoint(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, checkpoint: dict[str, Any]
    ) -> None:
        checkpoint[EMA_WEIGHTS] = self.shadow

    def on_load_checkpoint(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, checkpoint: dict[str, Any]
    ) -> None:
        self.shadow = checkpoint.get(EMA_WEIGHTS, {})
