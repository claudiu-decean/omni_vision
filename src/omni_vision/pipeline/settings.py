"""Try the settings of a stage without training it, so that mistakes show before an earlier stage
has run for hours."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from omni_vision.cache.reader import open_cache
from omni_vision.config import active_teachers
from omni_vision.core.errors import ConfigError
from omni_vision.core.registry import REGISTRY
from omni_vision.data.datamodule import OmniDataModule
from omni_vision.data.nuscenes import VAL_SPLITS
from omni_vision.models.omni import STRIDE, OmniModel
from omni_vision.training.callbacks import build_callbacks
from omni_vision.training.module import build_weighting, check_optimizer
from omni_vision.training.trainer import build_trainer
from omni_vision.utils.device import DeviceChoice


def check_settings(cfg: Mapping[str, Any], device: DeviceChoice, model: OmniModel) -> None:
    """Raise what training with ``cfg`` would raise, as far as it can be known without teachers."""
    _check_data(cfg["data"])
    for name in active_teachers(cfg):
        REGISTRY.get("teacher", str(cfg["teachers"][name].get("name")), path=f"teachers.{name}")
    if cfg["teacher_provider"]["mode"] == "offline":
        open_cache(cfg)
    check_optimizer(cfg["optim"])
    build_weighting(cfg["model"], model)
    trainer = cfg["trainer"]
    if not trainer.get("enable_checkpointing", True) or trainer.get("fast_dev_run"):
        raise ConfigError(
            "trainer.enable_checkpointing=false and trainer.fast_dev_run save no checkpoint, "
            "so the stage would have no result"
        )
    _check_monitor(trainer.get("monitor", "val/loss"), model)
    out_dir = Path(".")  # nothing is written before training starts
    build_trainer(trainer, False, out_dir, device, build_callbacks(cfg, out_dir))


def _check_data(data: Mapping[str, Any]) -> None:
    REGISTRY.get("dataset", str(data.get("name")), path="data")
    OmniDataModule(data)
    if "root" in data and not Path(data["root"]).is_dir():
        raise ConfigError(f"data.root is not a folder: {data['root']}")
    if data.get("val_split", "last") not in VAL_SPLITS:
        raise ConfigError(
            f"data.val_split is {data['val_split']!r}. Available: {', '.join(VAL_SPLITS)}"
        )
    size = data.get("image_size") or ()
    if any(int(side) % STRIDE for side in size):
        raise ConfigError(f"data.image_size must be divisible by {STRIDE}, got {list(size)}")


def _check_monitor(monitor: str | None, model: OmniModel) -> None:
    """The names of a task's own metrics are known only once it has validated."""
    known = ["val/loss", *(f"val/{task}/" for task in model.tasks)]
    if monitor is not None and monitor != known[0] and not monitor.startswith(tuple(known[1:])):
        raise ConfigError(
            f"trainer.monitor is '{monitor}', which is never logged. Use val/loss or a metric of "
            f"a task: {', '.join(f'{k}<metric>' for k in known[1:]) or '<no tasks>'}"
        )
