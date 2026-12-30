"""Locate, compose and validate the Hydra config tree."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from hydra import compose as _hydra_compose
from hydra import initialize_config_dir
from omegaconf import DictConfig

from omni_vision.core.errors import ConfigError

_HERE = Path(__file__).resolve().parent
# Wheel installs ship the tree inside the package; a source checkout uses <repo>/configs.
# Note: hatch's editable install also copies a snapshot to site-packages/omni_vision/configs,
# but the live src/ package wins on import, so the repo tree is what gets used.
_CANDIDATES = (_HERE / "configs", _HERE.parents[1] / "configs")


def find_config_dir(candidates: Iterable[Path] = _CANDIDATES) -> Path:
    tried = list(candidates)
    for c in tried:
        if (c / "config.yaml").is_file():
            return c
    raise ConfigError(
        "config tree not found at any of: "
        + ", ".join(str(t) for t in tried)
        + ". Reinstall omni-vision or run from a source checkout."
    )


CONFIG_DIR: Path = find_config_dir()


def compose(overrides: Sequence[str] = (), config_name: str = "config") -> DictConfig:
    """Compose the config tree outside a Hydra app (tests, notebooks, eval/export)."""
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return _hydra_compose(config_name=config_name, overrides=list(overrides))


def active_teachers(cfg: Mapping[str, Any] | DictConfig) -> list[str]:
    """Teachers some task actually uses; only these get loaded."""
    return sorted({str(t["teacher"]) for t in cfg["tasks"].values() if "teacher" in t})


def validate(cfg: DictConfig) -> None:
    """Cross-field checks Hydra cannot express. Raises ConfigError."""
    for group in ("teachers", "tasks"):
        for key, node in cfg.get(group, {}).items():
            if not isinstance(node, Mapping):
                raise ConfigError(
                    f"{group}.{key} is {node!r}, not a component config. To pick an option "
                    f"from the {group} group, use `{group}@{group}.{key}={node}`."
                )
    teachers = sorted(cfg.get("teachers", {}))
    for key, task in cfg.get("tasks", {}).items():
        if "teacher" in task and task.teacher not in teachers:
            raise ConfigError(
                f"tasks.{key}.teacher refers to '{task.teacher}', which is not configured. "
                f"Configured teachers: {', '.join(teachers) or '<none>'}"
            )
