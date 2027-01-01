"""Locate, compose and validate the Hydra config tree."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from hydra import compose as _hydra_compose
from hydra import initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig

from omni_vision.core.errors import ConfigError

INIT_WEIGHTS = ("auto", "ema", "raw")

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
    """Compose the config tree in tests, notebooks, eval/export, or inside a running Hydra app."""
    running = GlobalHydra.instance().hydra
    GlobalHydra.instance().clear()  # Hydra refuses to start twice
    try:
        with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
            return _hydra_compose(config_name=config_name, overrides=list(overrides))
    finally:
        GlobalHydra.instance().hydra = running


def active_teachers(cfg: Mapping[str, Any] | DictConfig) -> list[str]:
    """Teachers some task actually uses; only these get loaded."""
    return sorted({str(t["teacher"]) for t in cfg["tasks"].values() if "teacher" in t})


def check_names(key: str, value: Any) -> None:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ConfigError(
            f"{key} must be a list of module paths, such as [encoders.image], got {value!r}"
        )


def _validate_init(cfg: DictConfig) -> None:
    init = cfg.get("init") or {}
    if not init.get("ckpt"):
        return
    if cfg.get("ckpt_path"):
        raise ConfigError(
            "init.ckpt starts a new run and ckpt_path resumes one; set only one of them. "
            "A resumed run already has its weights."
        )
    if init["weights"] not in INIT_WEIGHTS:
        raise ConfigError(
            f"init.weights is '{init['weights']}'. Available: {', '.join(INIT_WEIGHTS)}"
        )
    check_names("init.modules", init["modules"])
    if not init["modules"]:
        raise ConfigError("init.modules is empty, so init.ckpt would have no effect")
    if not Path(init["ckpt"]).is_file():  # found now, not after the teachers are loaded
        raise ConfigError(f"init.ckpt: checkpoint not found: {init['ckpt']}")


def _validate_history(cfg: DictConfig) -> None:
    """The model must fuse the earlier frames that the data loads, no more and no others."""
    if "history" not in cfg.get("data", {}) or not cfg.model.get("bev_encoder"):
        return
    temporal = cfg.model.get("temporal") or {}
    loaded, fused = list(cfg.data.history or []), list(temporal.get("history") or [])
    if sorted(loaded) != sorted(fused):
        raise ConfigError(
            f"data.history is {loaded}, but model.temporal.history is {fused}; they must be the "
            "same. Without model.temporal, set data.history=[]"
        )


def validate(cfg: DictConfig) -> None:
    """Cross-field checks Hydra cannot express. Raises ConfigError."""
    if cfg.get("freeze") is not None:
        check_names("freeze", cfg["freeze"])
    _validate_init(cfg)
    for group in ("teachers", "tasks"):
        for key, node in cfg.get(group, {}).items():
            if not isinstance(node, Mapping):
                raise ConfigError(
                    f"{group}.{key} is {node!r}, not a component config. To pick an option "
                    f"from the {group} group, use `{group}@{group}.{key}={node}`."
                )
    _validate_history(cfg)
    teachers = sorted(cfg.get("teachers", {}))
    for key, task in cfg.get("tasks", {}).items():
        if "teacher" in task and task.teacher not in teachers:
            raise ConfigError(
                f"tasks.{key}.teacher refers to '{task.teacher}', which is not configured. "
                f"Configured teachers: {', '.join(teachers) or '<none>'}"
            )
