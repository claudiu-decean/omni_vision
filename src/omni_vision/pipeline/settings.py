"""Try the settings of a stage without training it.

Otherwise a mistake in a later stage would show only after an earlier one has run for hours.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from omni_vision.cache.reader import open_cache
from omni_vision.config import active_teachers
from omni_vision.core.errors import ConfigError
from omni_vision.core.registry import REGISTRY
from omni_vision.data.datamodule import LOADER_KEYS, OmniDataModule
from omni_vision.data.nuscenes import VAL_SPLITS
from omni_vision.models.omni import STRIDE, OmniModel
from omni_vision.training.callbacks import build_callbacks
from omni_vision.training.checkpoint import without_pretrained
from omni_vision.training.loggers import NO_WANDB, check_logger
from omni_vision.training.module import OmniLightningModule
from omni_vision.training.trainer import build_trainer
from omni_vision.utils.device import DeviceChoice

LOGGED = ("train/loss", "val/loss", "lr", "throughput_img_s", "mem_gb")


def try_settings(
    cfg: Mapping[str, Any], device: DeviceChoice, teacher_dims: dict[str, int]
) -> OmniModel:
    """Build everything that training with ``cfg`` needs, except teachers and data.

    Returns the student with random weights. Building the ``Trainer`` can change global settings
    of this process, such as ``trainer.deterministic``; training belongs in another process.
    """
    _check_data(cfg)
    for name in active_teachers(cfg):
        _check_arguments("teacher", cfg["teachers"][name], f"teachers.{name}")
    if cfg["teacher_provider"]["mode"] == "offline":
        open_cache(cfg)
    offline = {"teacher_provider": {"mode": "offline"}, "model": without_pretrained(cfg["model"])}
    module = OmniLightningModule({**cfg, **offline}, teacher_dims=teacher_dims)
    try:
        module.build_optimizer(total_steps=10)
    except (IndexError, KeyError, TypeError) as err:
        raise ConfigError(f"optim is not valid: {err!r}") from err
    check_logger(cfg["logger"])
    if cfg["logger"].get("name") == "wandb" and find_spec("wandb") is None:
        raise ConfigError(NO_WANDB)
    _check_trainer(cfg["trainer"], module.model)
    out_dir = Path(".")  # nothing is written before training starts
    build_trainer(cfg["trainer"], False, out_dir, device, build_callbacks(cfg, out_dir))
    return module.model


def _check_arguments(
    group: str, node: Mapping[str, Any], path: str, given: tuple[str, ...] = ()
) -> None:
    """``given`` are arguments that training fills in itself, so the config must not."""
    component = REGISTRY.get(group, str(node.get("name")), path=path)
    parameters = dict(inspect.signature(component).parameters)
    for key in given:
        parameters.pop(key, None)
    if any(p.kind is p.VAR_KEYWORD for p in parameters.values()):
        return
    if unknown := [k for k in node if k not in parameters and k != "name"]:
        raise ConfigError(
            f"{path} has unknown settings: {', '.join(unknown)}. Available: {', '.join(parameters)}"
        )


def _check_data(cfg: Mapping[str, Any]) -> None:
    data = cfg["data"]
    settings = {k: v for k, v in data.items() if k not in LOADER_KEYS}
    _check_arguments("dataset", settings, "data", given=("split", "seed"))
    OmniDataModule(data, seed=int(cfg["seed"])).loader([])  # type: ignore[arg-type]
    if "root" in data and not Path(data["root"]).is_dir():
        raise ConfigError(f"data.root is not a folder: {data['root']}")
    if data.get("num_val") == 0 and cfg["trainer"].get("limit_val_batches") != 0:
        raise ConfigError(
            "data.num_val is 0, so the stage would have no best.ckpt; "
            "to train without validation, also set trainer.limit_val_batches=0"
        )
    if data.get("val_split", "last") not in VAL_SPLITS:
        raise ConfigError(
            f"data.val_split is {data['val_split']!r}. Available: {', '.join(VAL_SPLITS)}"
        )
    size = data.get("image_size") or ()
    if any(int(side) % STRIDE for side in size):
        raise ConfigError(f"data.image_size must be divisible by {STRIDE}, got {list(size)}")


def _check_trainer(trainer: Mapping[str, Any], model: OmniModel) -> None:
    if not trainer.get("enable_checkpointing", True) or trainer.get("fast_dev_run"):
        raise ConfigError(
            "trainer.enable_checkpointing=false and trainer.fast_dev_run save no checkpoint, "
            "so the stage would have no result"
        )
    epochs, every = trainer.get("max_epochs"), trainer.get("check_val_every_n_epoch") or 1
    if epochs == 0:
        raise ConfigError("trainer.max_epochs is 0, so the stage would have no result")
    if trainer.get("limit_train_batches") == 0:
        raise ConfigError("trainer.limit_train_batches is 0, so the stage would have no result")
    if trainer.get("limit_val_batches") == 0:
        return  # the last checkpoint is also the best one, whatever the monitor is
    if epochs is not None and 0 < epochs < every:
        raise ConfigError(
            f"the stage never validates, but every stage of a pipeline needs a best.ckpt: "
            f"trainer.max_epochs={epochs} and trainer.check_val_every_n_epoch={every}"
        )
    monitor = trainer.get("monitor", "val/loss")
    # The names of a task's own metrics are known only once it has run.
    prefixes = [f"{stage}/{task}/" for task in model.tasks for stage in ("train", "val")]
    if monitor is not None and monitor not in LOGGED and not monitor.startswith(tuple(prefixes)):
        raise ConfigError(
            f"trainer.monitor is '{monitor}', which is never logged. Available: "
            f"{', '.join([*LOGGED, *(f'{p}<metric>' for p in prefixes)])}"
        )
