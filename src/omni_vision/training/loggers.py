"""Experiment trackers (``cfg.logger``): ``mlflow`` (default), ``wandb`` or ``none``."""

from __future__ import annotations

import importlib.metadata
import logging
import os
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from lightning.pytorch.loggers import Logger, MLFlowLogger, WandbLogger

from omni_vision.core.errors import ConfigError
from omni_vision.utils.redact import redact

log = logging.getLogger("omni_vision.loggers")

PIPELINE_ID = "OMNI_VISION_PIPELINE"  # set by the pipeline for its stages
LOGGERS = ("mlflow", "none", "wandb")
NO_WANDB = "logger=wandb needs the `wandb` extra: `uv sync --extra <torch variant> --extra wandb`"
VERSIONED = ("omni-vision", "torch", "lightning", "timm", "transformers")


def _mlflow(cfg: Mapping[str, Any], run_name: str) -> Logger:
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # no usage reports unless asked for
    return MLFlowLogger(
        experiment_name=cfg["experiment_name"],
        run_name=run_name,
        tracking_uri=cfg["tracking_uri"],
        log_model=cfg.get("log_model", True),
    )


def _wandb(cfg: Mapping[str, Any], out_dir: Path, run_name: str) -> Logger:
    offline = cfg.get("mode", "online") != "online"
    if not offline and not os.environ.get("WANDB_API_KEY"):
        log.warning(
            "no W&B login in the environment, so W&B runs offline in %s; "
            "upload later with `wandb sync`",
            out_dir,
        )
        offline = True
    if offline:
        os.environ["WANDB_MODE"] = "offline"  # W&B must never prompt for a login (AC6.2)
    try:
        return WandbLogger(
            project=cfg["project"],
            entity=cfg.get("entity"),
            name=run_name,
            save_dir=str(out_dir),
            offline=offline,
        )
    except ModuleNotFoundError as err:
        raise ConfigError(NO_WANDB) from err


def check_logger(cfg: Mapping[str, Any]) -> None:
    name = cfg.get("name", "none")
    if name not in LOGGERS:
        raise ConfigError(f"logger '{name}' is not supported. Available: {', '.join(LOGGERS)}")


def build_logger(cfg: Mapping[str, Any], out_dir: Path, run_name: str) -> Logger | Literal[False]:
    check_logger(cfg)
    name = cfg.get("name", "none")
    if name == "none":
        return False
    if name == "mlflow":
        return _mlflow(cfg, run_name)
    return _wandb(cfg, out_dir, run_name)


def git_sha() -> str:
    """Commit of the source checkout, with ``-dirty`` for local changes; ``unknown`` elsewhere."""
    git = shutil.which("git")
    if git is None:
        return "unknown"
    out = subprocess.run(  # noqa: S603 - fixed arguments
        [git, "describe", "--always", "--abbrev=40", "--dirty", "--exclude=*"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=False,
    )
    return out.stdout.strip() or "unknown"


def log_run_info(logger: Logger | Literal[False], cfg: Mapping[str, Any]) -> None:
    """Record the redacted config, the git commit and package versions (AC6.1)."""
    if logger is False:
        return
    info = {"git_sha": git_sha()}
    info |= {f"version.{p}": importlib.metadata.version(p) for p in VERSIONED}
    if pipeline := os.environ.get(PIPELINE_ID):
        info["pipeline"] = pipeline
    safe = redact(cfg)
    if isinstance(logger, MLFlowLogger):
        logger.log_hyperparams(safe)
        logger.experiment.log_dict(logger.run_id, safe, "config.yaml")
        for key, value in info.items():
            logger.experiment.set_tag(logger.run_id, key, value)
    else:
        logger.log_hyperparams({**safe, "run_info": info})
