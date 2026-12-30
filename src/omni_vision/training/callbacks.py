"""Training callbacks chosen by the config."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import lightning as pl
import torch
from lightning.pytorch.loggers import MLFlowLogger, WandbLogger

from omni_vision.core.types import IMAGE, Batch
from omni_vision.tasks.base import Task
from omni_vision.training.ema import StudentEMA
from omni_vision.training.module import OmniLightningModule
from omni_vision.utils.pca import pca_panel


class PcaImages(pl.Callback):
    """After each validation, draw teacher and student features for the first ``n`` samples.

    Writes ``<out_dir>/epoch<E>-<task>.png`` and sends it to the tracker.
    """

    def __init__(self, n: int, out_dir: Path) -> None:
        self.n, self.out_dir = n, out_dir
        self._batch: Batch | None = None

    def on_validation_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: Batch,
        batch_idx: int,
        *_: Any,
    ) -> None:
        if batch_idx == 0:
            self._batch = {k: v[: self.n] for k, v in batch.items()}

    @torch.no_grad()
    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        batch, self._batch = self._batch, None
        if batch is None or trainer.sanity_checking or not trainer.is_global_zero:
            return
        module = cast(OmniLightningModule, pl_module)
        tasks = {n: cast(Task, t) for n, t in module.model.tasks.items()}
        tasks = {n: t for n, t in tasks.items() if t.teacher is not None}
        if not tasks:
            return  # only distillation has teacher features to draw
        targets, outputs = module.provider(batch), module.model(batch)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        for name, task in tasks.items():
            panel = pca_panel(
                batch[IMAGE], targets[str(task.teacher)]["dense"], outputs[name]["dense"]
            )
            file = f"epoch{trainer.current_epoch:03d}-{name}.png"
            panel.save(self.out_dir / file)
            for logger in trainer.loggers:
                if isinstance(logger, MLFlowLogger):
                    logger.experiment.log_image(logger.run_id, panel, f"pca/{file}")
                elif isinstance(logger, WandbLogger):
                    logger.log_image(f"pca/{name}", [panel])


def build_callbacks(cfg: Mapping[str, Any], out_dir: Path) -> list[pl.Callback]:
    """EMA (``ema_decay``) and PCA images (``pca_images``); both can be turned off."""
    callbacks: list[pl.Callback] = []
    if cfg.get("ema_decay") is not None:
        callbacks.append(StudentEMA(float(cfg["ema_decay"])))
    if cfg.get("pca_images"):
        callbacks.append(PcaImages(int(cfg["pca_images"]), out_dir / "pca"))
    return callbacks
