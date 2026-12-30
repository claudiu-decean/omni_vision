"""Component registry: YAML configs select components by ``name`` instead of import paths.

Using names rather than Hydra ``_target_`` means a config file can never import or run
arbitrary code (see ADR-0002).
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

from omegaconf import DictConfig, OmegaConf

from omni_vision.core.errors import ConfigError, UnknownComponentError

T = TypeVar("T")

GROUPS: tuple[str, ...] = (
    "modality",
    "backbone",
    "neck",
    "fusion",
    "head",
    "task",
    "teacher",
    "dataset",
    "loss",
)
# Modules whose import registers the built-in components. The global registry imports them
# on first lookup, so callers never need side-effect imports.
BUILTIN_MODULES: tuple[str, ...] = (
    "omni_vision.losses.weighting",
    "omni_vision.models.encoders",
    "omni_vision.models.fusion",
    "omni_vision.models.neck",
    "omni_vision.tasks.distill",
    "omni_vision.teachers.tiny",
    "omni_vision.data.synthetic",
)
_FORBIDDEN_KEYS = frozenset({"_target_", "_partial_", "_args_", "_recursive_", "_convert_"})


class Registry:
    """Maps ``(group, name)`` to a factory (usually a class)."""

    def __init__(self, groups: tuple[str, ...] = GROUPS, builtins: Sequence[str] = ()) -> None:
        self._items: dict[str, dict[str, Callable[..., Any]]] = {g: {} for g in groups}
        self._builtins, self._builtins_loaded = tuple(builtins), not builtins

    def _load_builtins(self) -> None:
        if not self._builtins_loaded:
            self._builtins_loaded = True  # set first: the imports call register()
            for module in self._builtins:
                importlib.import_module(module)

    def register(self, group: str, name: str) -> Callable[[T], T]:
        table = self._table(group)

        def deco(obj: T) -> T:
            if name in table:
                raise ValueError(f"{group} component '{name}' is already registered")
            table[name] = obj  # type: ignore[assignment]
            return obj

        return deco

    def available(self, group: str) -> list[str]:
        self._load_builtins()
        return sorted(self._table(group))

    def get(self, group: str, name: str, *, path: str | None = None) -> Callable[..., Any]:
        self._load_builtins()
        table = self._table(group)
        if name not in table:
            raise UnknownComponentError(group, name, sorted(table), path=path)
        return table[name]

    def build(
        self, group: str, cfg: Mapping[str, Any], *, path: str | None = None, **extra: Any
    ) -> Any:
        """Instantiate ``cfg["name"]`` from ``group`` with the remaining keys as kwargs.

        ``path`` is the config location (e.g. ``model.neck``) used in error messages.
        ``extra`` kwargs override config values (used to inject runtime objects).
        """
        where = path or group
        if isinstance(cfg, DictConfig):
            cfg = OmegaConf.to_container(cfg, resolve=True)  # type: ignore[assignment]
        if not isinstance(cfg, Mapping):
            raise ConfigError(
                f"{where} must be a mapping with a 'name' key, got {type(cfg).__name__} {cfg!r}"
            )
        _reject_instantiate_keys(cfg, where)
        if "name" not in cfg:
            raise ConfigError(f"{where} needs a 'name' key, got keys {sorted(cfg)}")
        if "name" in extra:
            raise ConfigError(f"{where}: 'name' comes from the config, not from extra kwargs")
        kwargs = {k: v for k, v in cfg.items() if k != "name"}
        kwargs.update(extra)
        return self.get(group, str(cfg["name"]), path=path)(**kwargs)

    def _table(self, group: str) -> dict[str, Callable[..., Any]]:
        if group not in self._items:
            raise UnknownComponentError(group, "", sorted(self._items), group_known=False)
        return self._items[group]


def _reject_instantiate_keys(node: Any, where: str) -> None:
    """Refuse Hydra instantiate keys anywhere in a component config (ADR-0002)."""
    if isinstance(node, Mapping):
        bad = _FORBIDDEN_KEYS.intersection(node)
        if bad:
            raise ConfigError(
                f"{where} uses {sorted(bad)}; omni-vision builds components by 'name' through "
                "the registry, not by import path"
            )
        for k, v in node.items():
            _reject_instantiate_keys(v, f"{where}.{k}")
    elif isinstance(node, list | tuple):
        for i, v in enumerate(node):
            _reject_instantiate_keys(v, f"{where}[{i}]")


REGISTRY = Registry(builtins=BUILTIN_MODULES)
register = REGISTRY.register
build = REGISTRY.build
available = REGISTRY.available
