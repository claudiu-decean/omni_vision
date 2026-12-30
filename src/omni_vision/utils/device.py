"""Device and precision layer: turn ``cfg.trainer`` into a checked accelerator choice.

It runs before any model is built, so a missing accelerator fails fast (AC4.2) instead of
Lightning silently falling back.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from omni_vision.core.errors import AcceleratorUnavailableError, ConfigError

log = logging.getLogger("omni_vision.device")

# AC4.1: precision per accelerator, used for `precision: auto` (trainer=auto).
# MPS is full precision: under autocast, torch 2.16 randomly corrupts optimizer state there.
PRECISION = {"cpu": "32-true", "mps": "32-true", "cuda": "bf16-mixed"}
# Batch size per accelerator for trainer=auto: 32 GB Mac with online teachers, 24 GB GPU.
DEFAULT_BATCH = {"cpu": 8, "mps": 16, "cuda": 64}
# MPS lacks some ops; let them run on CPU (spec constraint). See apply_env for the caveat.
DEFAULT_ENV: dict[str, dict[str, str]] = {"mps": {"PYTORCH_ENABLE_MPS_FALLBACK": "1"}}
# Variables torch reads once, when it loads: setting them later has no effect.
_READ_AT_IMPORT = frozenset({"PYTORCH_ENABLE_MPS_FALLBACK"})
# omni-vision-only keys in configs/trainer/*.yaml, not Lightning Trainer kwargs.
OMNI_TRAINER_KEYS = ("batch_size", "compile", "env", "monitor", "monitor_mode")

_ALIASES = {"gpu": "cuda", "cuda": "cuda", "mps": "mps", "cpu": "cpu", "auto": "auto"}
_LIGHTNING_NAME = {"cpu": "cpu", "mps": "mps", "cuda": "gpu"}
_LABEL = {"cuda": "CUDA", "mps": "MPS (Apple GPU)"}


@dataclass(frozen=True)
class DeviceChoice:
    accelerator: str  # cpu | mps | cuda
    precision: str
    batch_size: int
    env: dict[str, str] = field(default_factory=dict)
    compile: bool = False


def _available(accelerator: str) -> bool:
    if accelerator == "cuda":
        return bool(torch.cuda.is_available())
    if accelerator == "mps":
        return bool(torch.backends.mps.is_available())
    return True


def resolve_device(trainer_cfg: Mapping[str, Any]) -> DeviceChoice:
    """Pick and check the accelerator. ``auto`` prefers CUDA, then MPS, then CPU (AC4.3)."""
    requested = str(trainer_cfg.get("accelerator", "auto"))
    if requested not in _ALIASES:
        raise ConfigError(
            f"trainer.accelerator '{requested}' is not supported. Use cpu, mps, cuda (gpu) or auto"
        )
    accel = _ALIASES[requested]
    is_auto = accel == "auto"
    if is_auto:
        accel = next(a for a in ("cuda", "mps", "cpu") if _available(a))
    elif not _available(accel):
        raise AcceleratorUnavailableError(
            f"trainer requests {_LABEL[accel]}, but it is not available on this machine. "
            "Use trainer=cpu, or trainer=auto to pick the best available accelerator."
        )
    precision = str(trainer_cfg.get("precision", "auto"))
    if precision == "auto":
        precision = PRECISION[accel]
    if accel == "mps" and "mixed" in precision:
        log.warning(
            "precision %s on MPS can randomly turn weights into NaN (seen with torch 2.16); "
            "trainer.precision=32-true is safe, and was faster on an M6",
            precision,
        )
    batch = DEFAULT_BATCH[accel] if is_auto else int(trainer_cfg.get("batch_size", 8))
    env = (
        {**DEFAULT_ENV.get(accel, {}), **(trainer_cfg.get("env") or {})}
        if is_auto
        else dict(trainer_cfg.get("env") or {})
    )
    choice = DeviceChoice(accel, precision, batch, env, bool(trainer_cfg.get("compile", False)))
    if is_auto:
        log.info("trainer=auto picked %s (precision %s, batch size %d)", accel, precision, batch)
    else:
        log.info("trainer uses %s (precision %s)", accel, precision)
    return choice


def trainer_kwargs(trainer_cfg: Mapping[str, Any], choice: DeviceChoice) -> dict[str, Any]:
    """Lightning ``Trainer`` kwargs: the config minus omni-only keys, with the checked device."""
    kwargs = {k: v for k, v in trainer_cfg.items() if k not in OMNI_TRAINER_KEYS}
    kwargs["accelerator"] = _LIGHTNING_NAME[choice.accelerator]
    kwargs["precision"] = choice.precision
    return kwargs


def apply_env(env: Mapping[str, str], environ: MutableMapping[str, str] = os.environ) -> None:
    """Set ``env`` for this process and its DataLoader workers, logging each change.

    ``PYTORCH_ENABLE_MPS_FALLBACK`` only takes effect if it was set before torch loaded, so
    when it was not, this warns with the command to run instead.
    """
    for key, value in env.items():
        if environ.get(key) == value:
            continue
        if key in _READ_AT_IMPORT and "torch" in sys.modules:
            log.warning(
                "%s=%s was not set when torch loaded, so it has no effect in this process. "
                "Run `export %s=%s` before training (make train does this).",
                key,
                value,
                key,
                value,
            )
        environ[key] = value
        log.info("set %s=%s", key, value)


def maybe_compile(model: nn.Module, *, enabled: bool) -> None:
    """``torch.compile`` the student in place (keeps state_dict keys); off by default."""
    if enabled:
        model.compile()
