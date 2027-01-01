"""Try the settings of a stage without training it.

Otherwise a mistake in a later stage would show only after an earlier one has run for hours.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from importlib.util import find_spec
from pathlib import Path
from typing import Any, cast

import torch

from omni_vision.cache.reader import open_cache
from omni_vision.components import build
from omni_vision.config import active_teachers
from omni_vision.core.errors import ConfigError
from omni_vision.core.registry import REGISTRY
from omni_vision.data.datamodule import LOADER_KEYS, OmniDataModule, collate
from omni_vision.data.nuscenes import VAL_SPLITS
from omni_vision.models.omni import STRIDE, OmniModel
from omni_vision.tasks.base import Task
from omni_vision.training.callbacks import build_callbacks
from omni_vision.training.checkpoint import without_pretrained
from omni_vision.training.loggers import NO_WANDB, check_logger
from omni_vision.training.module import LOGGED, OmniLightningModule
from omni_vision.training.trainer import build_trainer
from omni_vision.utils.device import DeviceChoice


def try_settings(
    cfg: Mapping[str, Any], device: DeviceChoice, teacher_dims: dict[str, int]
) -> OmniModel:
    """Build everything that training with ``cfg`` needs, except teachers and data.

    A detector is also tried on the first sample, so this then reads the tables of the dataset.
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
    _try_detectors(cfg, module.model)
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
    if data.get("num_train") == 0:
        raise ConfigError("data.num_train is 0, so there is nothing to train on")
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


@torch.no_grad()
def _try_detectors(cfg: Mapping[str, Any], model: OmniModel) -> None:
    """Run the tasks that learn from labeled boxes on one sample of the training data."""
    tasks = {name: cast(Task, task) for name, task in model.tasks.items()}
    tasks = {name: task for name, task in tasks.items() if task.reads_bev or task.reads_levels}
    if not tasks:
        return
    if distilled := [name for name, task in model.tasks.items() if cast(Task, task).teacher]:
        raise ConfigError(
            f"tasks.{distilled[0]} has a teacher, but teachers cannot read the images of several "
            "cameras that model.bev_encoder needs"
        )
    settings = {k: v for k, v in cfg["data"].items() if k not in LOADER_KEYS}
    dataset: Any = build("dataset", settings, path="data", split="train", seed=int(cfg["seed"]))
    # One sample need not have every class.
    classes = getattr(dataset, "num_classes", None)
    for name, task in tasks.items():
        known = getattr(task, "num_classes", None)
        if classes is not None and known is not None and known < classes:
            raise ConfigError(
                f"tasks.{name}.num_classes is {known}, but the data has {classes} classes"
            )
    batch = collate([dataset[0]])
    out = model.eval()(batch, tasks=list(tasks))
    # Without validation, the last checkpoint is also the best one, whatever the monitor is.
    unused = cfg["trainer"].get("limit_val_batches") == 0
    monitor = "" if unused else str(cfg["trainer"].get("monitor"))
    for name, task in tasks.items():
        target = task.targets(batch, {})
        logged = {*task.loss(out[name], target), *task.metrics(out[name], target)}
        if task.epoch_metric is not None:
            task.update_epoch_metric(out[name], batch)
            logged |= set(task.epoch_metric.compute())
        if (
            monitor.startswith(f"val/{name}/")
            and monitor.removeprefix(f"val/{name}/") not in logged
        ):
            raise ConfigError(
                f"trainer.monitor is '{monitor}', which is never logged. Available for this task: "
                f"{', '.join(sorted(logged))}"
            )
    model.train()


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
