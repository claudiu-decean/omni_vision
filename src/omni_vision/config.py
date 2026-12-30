"""Locate and compose the Hydra config tree."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from hydra import compose as _hydra_compose
from hydra import initialize_config_dir
from omegaconf import DictConfig

_PKG_CONFIGS = Path(__file__).resolve().parent / "configs"  # shipped in the wheel
_REPO_CONFIGS = Path(__file__).resolve().parents[2] / "configs"  # source checkout
CONFIG_DIR: Path = _PKG_CONFIGS if _PKG_CONFIGS.is_dir() else _REPO_CONFIGS


def compose(overrides: Sequence[str] = (), config_name: str = "config") -> DictConfig:
    """Compose the config tree outside a Hydra app (tests, notebooks, eval/export)."""
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return _hydra_compose(config_name=config_name, overrides=list(overrides))
