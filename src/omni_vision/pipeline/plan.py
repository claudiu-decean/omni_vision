"""Read the ``stages`` of a pipeline config and find every mistake before training starts."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hydra.errors import HydraException
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException
from torch import Tensor

from omni_vision.cli.train import resolve_run_config
from omni_vision.config import INIT_WEIGHTS, active_teachers, check_names, compose
from omni_vision.core.errors import ConfigError, OmniVisionError
from omni_vision.models.omni import OmniModel
from omni_vision.models.select import select_modules
from omni_vision.training.checkpoint import (
    build_student,
    read_checkpoint,
    student_weights,
    weight_differences,
)

STAGE_KEYS = ("overrides", "ckpt", "init", "freeze")
INIT_DEFAULTS = {"from": None, "ckpt": "best", "weights": "auto", "modules": ("encoders.image",)}
CKPTS = ("best", "last")
# Set by the pipeline itself, so a stage must not override them.
RESERVED = ("ckpt_path", "init", "freeze", "hydra.run.dir")


@dataclass(frozen=True)
class StageInit:
    stage: str  # start from this stage's checkpoint
    ckpt: str
    weights: str
    modules: tuple[str, ...]


@dataclass(frozen=True)
class Stage:
    name: str
    overrides: tuple[str, ...]  # of the training config, with the pipeline's `common` first
    ckpt: Path | None  # an existing checkpoint; the stage is not trained
    init: StageInit | None
    freeze: tuple[str, ...]


def load_plan(cfg: DictConfig) -> list[Stage]:
    """The stages in the order to run them. Raises ``ConfigError`` naming the wrong key."""
    plain: dict[str, Any] = OmegaConf.to_container(cfg, resolve=True)  # type: ignore[assignment]
    common = plain.get("common") or []
    parsed = {str(n): _parse(str(n), s or {}, common) for n, s in (plain["stages"] or {}).items()}
    if not parsed:
        raise ConfigError("stages is empty: a pipeline needs at least one stage")
    stages = _in_order(parsed)
    _check(stages)
    return stages


def _choice(key: str, value: Any, available: Sequence[str]) -> str:
    if value not in available:
        raise ConfigError(f"{key} is {value!r}. Available: {', '.join(available)}")
    return str(value)


def _known_keys(path: str, node: Any, available: Sequence[str]) -> None:
    if not isinstance(node, Mapping):
        raise ConfigError(f"{path} is {node!r}, but it must have keys: {', '.join(available)}")
    if unknown := [str(k) for k in node if k not in available]:
        raise ConfigError(
            f"{path} has unknown keys: {', '.join(unknown)}. Available: {', '.join(available)}"
        )


def _parse(name: str, node: Any, common: Sequence[str]) -> Stage:
    path = f"stages.{name}"
    if not re.fullmatch(r"[\w-]+", name):
        raise ConfigError(f"stage name '{name}' is also a folder: use letters, digits, _ and -")
    _known_keys(path, node, STAGE_KEYS)
    overrides = [str(o) for o in (*common, *(node.get("overrides") or []))]
    for override in overrides:
        key = override.lstrip("+~").split("=")[0]
        if any(key == r or key.startswith(f"{r}.") for r in RESERVED):
            raise ConfigError(
                f"{path}.overrides sets '{key}', which the pipeline sets itself; "
                f"use {path}.init, {path}.freeze or {path}.ckpt"
            )
    freeze = node.get("freeze")
    check_names(f"{path}.freeze", [] if freeze is None else freeze)
    init = None
    if node.get("init") is not None:
        _known_keys(f"{path}.init", node["init"], tuple(INIT_DEFAULTS))
        values = {**INIT_DEFAULTS, **node["init"]}
        if not values["from"]:
            raise ConfigError(f"{path}.init.from is missing: name the stage to start from")
        check_names(f"{path}.init.modules", values["modules"])
        if not values["modules"]:
            raise ConfigError(f"{path}.init.modules is empty")
        init = StageInit(
            stage=str(values["from"]),
            ckpt=_choice(f"{path}.init.ckpt", values["ckpt"], CKPTS),
            weights=_choice(f"{path}.init.weights", values["weights"], INIT_WEIGHTS),
            modules=tuple(values["modules"]),
        )
    ckpt = Path(node["ckpt"]).absolute() if node.get("ckpt") else None
    if ckpt and not ckpt.is_file():
        raise ConfigError(f"{path}.ckpt: checkpoint not found: {ckpt}")
    return Stage(name, tuple(overrides), ckpt, init, tuple(freeze or ()))


def _in_order(stages: Mapping[str, Stage]) -> list[Stage]:
    done: dict[str, Stage] = {}

    def add(stage: Stage, waiting: tuple[str, ...]) -> None:
        if stage.name in waiting:
            cycle = " -> ".join((*waiting[waiting.index(stage.name) :], stage.name))
            raise ConfigError(f"stages.{stage.name}.init.from makes a cycle: {cycle}")
        if stage.name in done:
            return
        if stage.init:
            if stage.init.stage not in stages:
                raise ConfigError(
                    f"stages.{stage.name}.init.from refers to '{stage.init.stage}', which is not "
                    f"a stage. Stages: {', '.join(stages)}"
                )
            add(stages[stage.init.stage], (*waiting, stage.name))
        done[stage.name] = stage

    for stage in stages.values():
        add(stage, ())
    return list(done.values())


class _Preview:
    """What a stage will produce, known without training it."""

    def __init__(self, stage: Stage) -> None:
        self.stage = stage
        self.ckpt: dict[str, Any] | None = None
        self.model: OmniModel | None = None
        if stage.ckpt:
            self.ckpt = read_checkpoint(stage.ckpt)
            self.cfg: dict[str, Any] = self.ckpt["hyper_parameters"]
            return
        path = f"stages.{stage.name}"
        try:
            composed = compose(stage.overrides)
        except (HydraException, OmegaConfBaseException) as err:
            raise ConfigError(f"{path}.overrides: {err}") from err
        try:
            self.cfg, _ = resolve_run_config(composed)
            # The real sizes need the teachers; only the shapes of distillation heads depend on it.
            self.model = build_student(self.cfg, dict.fromkeys(active_teachers(self.cfg), 1))
        except (OmniVisionError, OmegaConfBaseException) as err:
            raise ConfigError(f"{path}: {err}") from err

    def weights(self, module: str, choice: Any) -> dict[str, Tensor]:
        if self.ckpt is not None:
            assert self.stage.ckpt is not None  # noqa: S101 - narrows the type
            state = student_weights(self.ckpt, self.stage.ckpt, choice)
        else:
            assert self.model is not None  # noqa: S101 - narrows the type
            state = self.model.state_dict()
        prefix = f"{module}."
        return {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}


def _check(stages: Sequence[Stage]) -> None:
    previews: dict[str, _Preview] = {}
    for stage in stages:
        previews[stage.name] = preview = _Preview(stage)
        if preview.model is None:  # not trained, so neither init nor freeze is used
            continue
        select_modules(preview.model, stage.freeze, key=f"stages.{stage.name}.freeze")
        if stage.init:
            _check_modules(preview.model, stage.name, stage.init, previews[stage.init.stage])
        source = stage.init
        while source:
            earlier = previews[source.stage]
            _check_split(stage.name, preview.cfg["data"], source.stage, earlier.cfg["data"])
            source = earlier.stage.init


def _check_modules(model: OmniModel, name: str, init: StageInit, source: _Preview) -> None:
    key = f"stages.{name}.init.modules"
    for module_name, module in select_modules(model, init.modules, key=key).items():
        weights = source.weights(module_name, init.weights)
        if not weights:
            raise ConfigError(f"{key}: stage '{init.stage}' has no weights for '{module_name}'")
        if module_name.split(".")[0] == "tasks":
            continue  # the size of a distillation head is known only once its teacher is loaded
        if problems := weight_differences(module.state_dict(), weights):
            shown = "\n  ".join(problems[:5])
            raise ConfigError(
                f"{key}: '{module_name}' does not match stage '{init.stage}':\n  {shown}"
            )


def _check_split(name: str, data: Mapping[str, Any], source: str, other: Mapping[str, Any]) -> None:
    """Refuse a source stage that may have trained on scenes this stage validates on."""

    def split(d: Mapping[str, Any]) -> dict[str, Any] | None:
        if "val_scenes" in d:  # nuScenes; checkpoints from before `val_split` used `last`
            if d.get("val_split", "last") == "official":
                return {"val_split": "official", "version": d["version"]}
            return {"val_split": "last", "val_scenes": d["val_scenes"], "version": d["version"]}
        if "val_fraction" in d:
            return {"root": str(d["root"]), "val_fraction": d["val_fraction"]}
        return None

    mine, theirs = split(data), split(other)
    if mine is None or theirs is None or mine == theirs:
        return
    if ("root" in mine or "root" in theirs) and mine.get("root") != theirs.get("root"):
        return  # other images
    full, mini = ({"val_split": "official", "version": f"v1.0-{v}"} for v in ("trainval", "mini"))
    if (theirs, mine) == (full, mini):
        return  # mini's val scenes are all in the val scenes of trainval; its train scenes are not
    raise ConfigError(
        f"stages.{name} validates on {_show(mine)}, but it starts from stage '{source}', which "
        f"used {_show(theirs)}. '{source}' may have trained on the validation data of '{name}'; "
        "set the same split in both"
    )


def _show(split: Mapping[str, Any]) -> str:
    return " ".join(f"data.{k}={v}" for k, v in split.items())
