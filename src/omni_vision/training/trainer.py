"""Build the Lightning ``Trainer`` and logger from ``cfg.trainer`` and ``cfg.logger``.

The accelerator comes from the device layer (``omni_vision.utils.device``); experiment
tracking (#8) adds the MLflow and W&B loggers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import lightning as pl

from omni_vision.core.errors import ConfigError
from omni_vision.utils.device import DeviceChoice, trainer_kwargs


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
    device: DeviceChoice,
    callbacks: Sequence[pl.Callback] = (),
) -> pl.Trainer:
    return pl.Trainer(
        logger=build_logger(logger_cfg),
        callbacks=list(callbacks),
        default_root_dir=str(out_dir),
        **trainer_kwargs(trainer_cfg, device),
    )
