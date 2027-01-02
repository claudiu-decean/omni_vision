"""Train: ``python -m omni_vision.cli.train [experiment=poc_distill] [key=value ...]``.

Hydra writes the resolved config and the overrides to ``<run dir>/.hydra`` (AC1.3);
``best.ckpt`` and ``last.ckpt`` go to ``<run dir>/checkpoints``. Resume with
``ckpt_path=<run dir>/checkpoints/last.ckpt``.
Start a new run from another run's backbone with ``init.ckpt=<path>``, and keep modules fixed
with ``freeze=[encoders.image]``.
"""

from __future__ import annotations

import copy
import logging
import signal
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import hydra
import lightning as pl
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.utilities.exceptions import SIGTERMException
from omegaconf import DictConfig, OmegaConf, open_dict

from omni_vision.cache.reader import open_cache
from omni_vision.config import CONFIG_DIR, validate
from omni_vision.core.errors import ConfigError
from omni_vision.core.types import IMAGE
from omni_vision.data.datamodule import OmniDataModule
from omni_vision.models.omni import OmniModel
from omni_vision.pipeline.splits import leaks
from omni_vision.tasks.base import Task
from omni_vision.training.callbacks import build_callbacks
from omni_vision.training.checkpoint import init_modules
from omni_vision.training.loggers import build_logger, log_run_info
from omni_vision.training.module import OmniLightningModule
from omni_vision.training.trainer import build_trainer
from omni_vision.utils.device import DeviceChoice, apply_env, maybe_compile, resolve_device

log = logging.getLogger("omni_vision.train")


def resolve_run_config(cfg: DictConfig) -> tuple[dict[str, Any], DeviceChoice]:
    """Validate, pick the device, and resolve the config with the device's values.

    The chosen batch size and precision are written into ``trainer`` before resolving, so
    ``data.batch_size: ${trainer.batch_size}`` follows the accelerator ``auto`` picked.
    """
    validate(cfg)
    choice = resolve_device(OmegaConf.to_container(cfg.trainer, resolve=True))  # type: ignore[arg-type]
    cfg = copy.deepcopy(cfg)
    with open_dict(cfg):
        cfg.trainer.accelerator = choice.accelerator
        cfg.trainer.precision = choice.precision
        cfg.trainer.batch_size = choice.batch_size
        cfg.trainer.env = choice.env
    plain: dict[str, Any] = OmegaConf.to_container(cfg, resolve=True)  # type: ignore[assignment]
    return plain, choice


def warn_about_leaks(
    runs: Sequence[Mapping[str, Any]], cfg: Mapping[str, Any], ckpt: str = "init.ckpt"
) -> None:
    """Warn if ``runs``, the data history of ``ckpt``, saw data that ``cfg`` validates on."""
    found: set[str] = set()
    for run in runs:
        try:
            found.update(leaks(run, cfg))
        except ConfigError as err:  # it used a dataset that is not known here
            log.warning("cannot tell whether %s has seen the validation data: %s", ckpt, err)
    if seen := sorted(found):
        log.warning(
            "%s was trained on data that this run validates on, so its scores will be "
            "too good: %s. Use the same data split as that run",
            ckpt,
            ", ".join(seen[:5]) + (", ..." if len(seen) > 5 else ""),
        )


def warn_about_frozen_encoder(model: OmniModel) -> None:
    """Warn if a task that exists to train the image encoder cannot do so."""
    names = [name for name, task in model.tasks.items() if cast(Task, task).reads_levels]
    if names and not any(p.requires_grad for p in model.encoders[IMAGE].parameters()):
        log.warning(
            "the image encoder is frozen, so perspective supervision (tasks.%s) cannot adapt it. "
            "Fine-tune the encoder, or remove the task with ~tasks.%s",
            names[0],
            names[0],
        )


def train(
    cfg: DictConfig, out_dir: Path, callbacks: Sequence[pl.Callback] = ()
) -> tuple[OmniLightningModule, pl.Trainer]:
    plain, device = resolve_run_config(cfg)  # fails fast, before any model is built (AC4.2)
    apply_env(device.env)
    offline = plain["teacher_provider"]["mode"] == "offline"
    cache = open_cache(plain) if offline else None  # a stale cache fails here, before any work
    logger = build_logger(plain["logger"], out_dir, run_name=str(plain["run_name"]))
    all_callbacks = [*build_callbacks(plain, out_dir), *callbacks]
    trainer = build_trainer(plain["trainer"], logger, out_dir, device, all_callbacks)
    init = plain.get("init") or {}
    if init.get("ckpt"):  # do not download weights that the checkpoint replaces
        for key, encoder in plain["model"]["encoders"].items():
            if encoder.get("pretrained") and {"encoders", f"encoders.{key}"} & {*init["modules"]}:
                encoder["pretrained"] = False
    pl.seed_everything(int(plain["seed"]), workers=True, verbose=False)
    module = OmniLightningModule(plain, teacher_dims=cache.dims if cache else None)
    if init.get("ckpt"):
        module.data_history = init_modules(
            module.model, init["ckpt"], init["modules"], init["weights"], plain["data"]
        )
        module.model.invalidate_frozen_cache()
        warn_about_leaks(module.data_history, plain)
    warn_about_frozen_encoder(module.model)
    maybe_compile(module.model, enabled=device.compile)
    log_run_info(logger, plain)
    trainer.fit(
        module,
        datamodule=OmniDataModule(plain["data"], seed=int(plain["seed"]), cache=cache),
        ckpt_path=plain["ckpt_path"],
        weights_only=True,
    )
    return module, trainer


@hydra.main(config_path=str(CONFIG_DIR), config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:  # pragma: no cover - run in a subprocess by TC6
    try:
        train(cfg, Path(HydraConfig.get().runtime.output_dir))
    except SIGTERMException:  # exits with 0 by itself, as if the training had finished
        sys.exit(128 + signal.SIGTERM)


if __name__ == "__main__":  # pragma: no cover
    main()
