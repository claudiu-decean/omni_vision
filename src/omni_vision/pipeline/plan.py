"""Read the ``stages`` of a pipeline config and find every mistake before training starts."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from omegaconf import DictConfig, OmegaConf
from torch import Tensor

from omni_vision.cli.train import resolve_run_config
from omni_vision.config import INIT_WEIGHTS, active_teachers, check_names, compose
from omni_vision.core.errors import ConfigError
from omni_vision.models.omni import OmniModel
from omni_vision.models.select import select_modules
from omni_vision.pipeline.splits import leaks
from omni_vision.training.checkpoint import (
    TEACHER_DIMS,
    Weights,
    build_student,
    read_checkpoint,
    student_weights,
    weight_differences,
)

STAGE_KEYS = ("overrides", "ckpt", "init", "freeze")
INIT_DEFAULTS = {"from": None, "ckpt": "best", "weights": "auto", "modules": ("encoders.image",)}
CKPTS = ("best", "last")
# Set by the pipeline itself, so a stage must not override them.
RESERVED = ("ckpt_path", "init", "freeze", "hydra")


@dataclass(frozen=True)
class StageInit:
    stage: str  # start from this stage's checkpoint
    ckpt: str
    weights: Weights
    modules: tuple[str, ...]


@dataclass(frozen=True)
class Stage:
    name: str
    overrides: tuple[str, ...]  # of the training config, with the pipeline's `common` first
    ckpt: Path | None  # an existing checkpoint; the stage is not trained
    init: StageInit | None
    freeze: tuple[str, ...]


def load_plan(cfg: DictConfig) -> list[Stage]:
    """The stages in the order to run them. Raises ``ConfigError`` naming the wrong key.

    A stage with a checkpoint is not trained, and neither is a stage that only led to it.
    """
    # Overrides belong to the training config, so `${...}` in them is resolved there, not here.
    plain: dict[str, Any] = OmegaConf.to_container(cfg, resolve=False)  # type: ignore[assignment]
    common = _strings("common", plain.pop("common", None))
    nodes = plain.get("stages")
    if not nodes or not isinstance(nodes, dict):
        raise ConfigError("stages must be a mapping with at least one stage")
    overrides = {n: s.pop("overrides", None) for n, s in nodes.items() if isinstance(s, dict)}
    resolved: Any = OmegaConf.to_container(OmegaConf.create(plain), resolve=True)
    nodes = resolved["stages"]
    parsed = {str(n): _parse(str(n), s or {}, common, overrides.get(n)) for n, s in nodes.items()}
    stages = _needed(_in_order(parsed))
    _check(stages)
    return stages


def _strings(key: str, value: Any) -> tuple[str, ...]:
    if value is not None and not isinstance(value, list):
        raise ConfigError(f"{key} must be a list of overrides, such as [seed=1], got {value!r}")
    return tuple(str(v) for v in value or ())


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


def _parse(name: str, node: Any, common: tuple[str, ...], own: Any) -> Stage:
    path = f"stages.{name}"
    if not re.fullmatch(r"[\w-]+", name):
        raise ConfigError(f"stage name '{name}' is also a folder: use letters, digits, _ and -")
    _known_keys(path, node, STAGE_KEYS)
    overrides = (*common, *_strings(f"{path}.overrides", own))
    for override in overrides:
        key = override.lstrip("+~").split("=")[0]
        if any(key == r or key.startswith((f"{r}.", f"{r}/")) for r in RESERVED):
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
            weights=cast(Weights, _choice(f"{path}.init.weights", values["weights"], INIT_WEIGHTS)),
            modules=tuple(values["modules"]),
        )
    ckpt = Path(node["ckpt"]).absolute() if node.get("ckpt") else None
    if ckpt and not ckpt.is_file():
        raise ConfigError(f"{path}.ckpt: checkpoint not found: {ckpt}")
    return Stage(name, overrides, ckpt, init, tuple(freeze or ()))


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


def _needed(stages: Sequence[Stage]) -> list[Stage]:
    needed: list[Stage] = []
    for stage in reversed(stages):
        users = [s for s in stages if s.init and s.init.stage == stage.name]
        if not users or any(u in needed and not u.ckpt for u in users):
            needed.insert(0, stage)
    if all(s.ckpt for s in needed):
        raise ConfigError("nothing to train: every stage has a ckpt")
    return needed


class _Preview:
    """What a stage will produce, known without training it."""

    def __init__(self, stage: Stage, source: _Preview | None) -> None:
        self.stage, self.source = stage, source
        path = f"stages.{stage.name}"
        try:
            if stage.ckpt:
                path = f"{path}.ckpt"
                self._read(stage.ckpt)
            else:
                self._build(stage)
        except Exception as err:  # whatever fails here would fail when the stage is trained
            raise ConfigError(f"{path}: {err}") from err

    def _read(self, path: Path) -> None:
        self.ckpt = read_checkpoint(path)
        self.model: OmniModel | None = None
        self.cfg: dict[str, Any] = self.ckpt["hyper_parameters"]
        self.dims: dict[str, int] = self.ckpt[TEACHER_DIMS]

    def _build(self, stage: Stage) -> None:
        composed = compose(stage.overrides)
        if composed.freeze or composed.init.ckpt or composed.ckpt_path:
            raise ConfigError(
                "the training config sets freeze, init.ckpt or ckpt_path, for example in its "
                "experiment; the pipeline sets them itself"
            )
        self.cfg, _ = resolve_run_config(composed)
        if self.cfg["trainer"].get("enable_checkpointing") is False:
            raise ConfigError("trainer.enable_checkpointing is false, so there is no result")
        self.dims = self._teacher_dims()
        self.model = build_student(self.cfg, self.dims)

    def _teacher_dims(self) -> dict[str, int]:
        """Sizes of the distillation heads, known only once the teachers are loaded.

        Without them, a head is compared as if its teacher had the size of the source's teacher.
        """
        dims = dict.fromkeys(active_teachers(self.cfg), 1)
        for name, task in self.cfg["tasks"].items():
            if self.source and "teacher" in task:
                used = self.source.cfg["tasks"].get(name, {}).get("teacher")
                known = self.source.dims
                dims[task["teacher"]] = known.get(task["teacher"], known.get(used, 1))
        return dims

    def weights(self, choice: Weights) -> dict[str, Tensor]:
        if self.model is None:
            return student_weights(self.ckpt, str(self.stage.ckpt), choice)
        if choice == "ema" and not self.cfg.get("ema_decay"):
            raise ConfigError(f"stage '{self.stage.name}' has no EMA weights: set its ema_decay")
        return self.model.state_dict()


def _check(stages: Sequence[Stage]) -> None:
    previews: dict[str, _Preview] = {}
    for stage in stages:
        source = previews.get(stage.init.stage) if stage.init else None
        previews[stage.name] = preview = _Preview(stage, source)
        if preview.model is None:  # not trained, so neither init nor freeze is used
            continue
        if stage.init and source:
            _check_modules(preview.model, stage.name, stage.init, source)
        _check_freeze(preview, stage)
        while source:
            _check_split(preview, source)
            source = None if source.stage.ckpt else source.source


def _check_freeze(preview: _Preview, stage: Stage) -> None:
    assert preview.model is not None  # noqa: S101 - narrows the type
    key = f"stages.{stage.name}.freeze"
    frozen = select_modules(preview.model, stage.freeze, key=key)
    for module in frozen.values():
        module.requires_grad_(False)
    if not any(p.requires_grad for p in preview.model.parameters()):
        raise ConfigError(f"{key} covers every module with parameters: nothing to train")


def _check_modules(model: OmniModel, name: str, init: StageInit, source: _Preview) -> None:
    key = f"stages.{name}.init"
    modules = select_modules(model, init.modules, key=f"{key}.modules")
    try:
        state = source.weights(init.weights)
    except ConfigError as err:
        raise ConfigError(f"{key}.weights: {err}") from err
    for module_name, module in modules.items():
        prefix = f"{module_name}."
        weights = {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
        if not weights:
            raise ConfigError(
                f"{key}.modules: stage '{init.stage}' has no weights for '{module_name}'"
            )
        if problems := weight_differences(module.state_dict(), weights):
            shown = "\n  ".join(problems[:5])
            raise ConfigError(
                f"{key}.modules: '{module_name}' does not match stage '{init.stage}':\n  {shown}"
            )


def _check_split(target: _Preview, source: _Preview) -> None:
    if found := leaks(source.cfg, target.cfg):
        more = f" and {len(found) - 5} more" if len(found) > 5 else ""
        raise ConfigError(
            f"stages.{target.stage.name} validates on data that stage '{source.stage.name}' may "
            f"have trained on: {', '.join(found[:5])}{more}. "
            f"It starts from '{source.stage.name}', so use the same split in both"
        )
