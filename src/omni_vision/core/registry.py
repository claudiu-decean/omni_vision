"""Component registry: YAML configs select components by ``name`` instead of import paths.

Using names rather than Hydra ``_target_`` means a config file can never import or run
arbitrary code (see ADR-0002).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, TypeVar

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
_FORBIDDEN_KEYS = frozenset({"_target_", "_partial_", "_args_", "_recursive_", "_convert_"})


class Registry:
    """Maps ``(group, name)`` to a factory (usually a class)."""

    def __init__(self, groups: tuple[str, ...] = GROUPS) -> None:
        self._items: dict[str, dict[str, Callable[..., Any]]] = {g: {} for g in groups}

    def register(self, group: str, name: str) -> Callable[[T], T]:
        table = self._table(group)

        def deco(obj: T) -> T:
            if name in table:
                raise ValueError(f"{group} component '{name}' is already registered")
            table[name] = obj  # type: ignore[assignment]
            return obj

        return deco

    def available(self, group: str) -> list[str]:
        return sorted(self._table(group))

    def get(self, group: str, name: str) -> Callable[..., Any]:
        table = self._table(group)
        if name not in table:
            raise UnknownComponentError(group, name, sorted(table))
        return table[name]

    def build(self, group: str, cfg: Mapping[str, Any], **extra: Any) -> Any:
        """Instantiate ``cfg["name"]`` from ``group`` with the remaining keys as kwargs.

        ``extra`` kwargs override config values (used to inject runtime objects).
        """
        bad = _FORBIDDEN_KEYS.intersection(cfg)
        if bad:
            raise ConfigError(
                f"{group} config uses {sorted(bad)}; omni-vision builds components by "
                "'name' through the registry, not by import path"
            )
        if "name" not in cfg:
            raise ConfigError(f"{group} config needs a 'name' key, got keys {sorted(cfg)}")
        kwargs = {k: v for k, v in cfg.items() if k != "name"}
        kwargs.update(extra)
        return self.get(group, str(cfg["name"]))(**kwargs)

    def _table(self, group: str) -> dict[str, Callable[..., Any]]:
        if group not in self._items:
            raise UnknownComponentError(group, "", sorted(self._items), group_known=False)
        return self._items[group]


REGISTRY = Registry()
register = REGISTRY.register
build = REGISTRY.build
available = REGISTRY.available
