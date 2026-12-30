"""Build the Lightning ``Trainer`` and logger from ``cfg.trainer`` and ``cfg.logger``.

The device layer (#5) adds accelerator checks and per-hardware defaults; experiment
tracking (#8) adds the MLflow and W&B loggers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import lightning as pl

from omni_vision.core.errors import ConfigError

# omni-vision-only keys in configs/trainer/*.yaml, not Lightning Trainer kwargs.
OMNI_TRAINER_KEYS = ("batch_size", "compile", "env")


def build_logger(cfg: Mapping[str, Any]) -> Literal[False]:
    name = cfg.get("name", "none")
    if name == "none":
        return False
    raise ConfigError(
        f"logger '{name}' is not available yet (experiment tracking lands in #8); use logger=none"
    )


def build_trainer(
    trainer_cfg: Mapping[str, Any],
    logger_cfg: Mapping[str, Any],
    out_dir: Path,
    callbacks: Sequence[pl.Callback] = (),
) -> pl.Trainer:
    kwargs = {k: v for k, v in trainer_cfg.items() if k not in OMNI_TRAINER_KEYS}
    if kwargs.get("precision") == "auto":
        kwargs["precision"] = None  # Lightning's default until the device layer picks per device
    return pl.Trainer(
        logger=build_logger(logger_cfg),
        callbacks=list(callbacks),
        default_root_dir=str(out_dir),
        **kwargs,
    )
