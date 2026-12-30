"""Contracts of exchangeable components, checked when the model is built.

A contract lists the attributes that other parts of the model read. Components are checked by
these attributes, not by class, so any registered ``nn.Module`` that has them can be used.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from omni_vision.core.errors import ConfigError

PYRAMID_STRIDES = (4, 8, 16, 32)


@dataclass(frozen=True)
class Attribute:
    expected: str  # completes "it must be ..."
    accepts: Callable[[Any], bool]


Contract = Mapping[str, Attribute]


def _is_size(value: Any) -> bool:
    return isinstance(value, int) and value > 0


def _is_pyramid(value: Any) -> bool:
    return (
        isinstance(value, list | tuple)
        and len(value) == len(PYRAMID_STRIDES)
        and all(map(_is_size, value))
    )


_SIZE = Attribute("a positive int", _is_size)

ENCODER: Contract = {
    "modality": Attribute("the batch key it reads", lambda v: isinstance(v, str)),
    "out_channels": _SIZE,
}
IMAGE_ENCODER: Contract = {
    **ENCODER,
    "channels": Attribute("the channels of its four output maps", _is_pyramid),
    "strides": Attribute(
        f"{list(PYRAMID_STRIDES)}, the strides of its output maps",
        lambda v: _is_pyramid(v) and tuple(v) == PYRAMID_STRIDES,
    ),
}
NECK: Contract = {"out_channels": _SIZE, "summary_channels": _SIZE}


def check_contract(component: object, contract: Contract, *, path: str, name: str) -> None:
    """Raise ``ConfigError`` naming the config path and the first attribute that is wrong."""
    for attribute, rule in contract.items():
        if not hasattr(component, attribute):
            problem = "is missing"
        elif not rule.accepts(value := getattr(component, attribute)):
            problem = f"is {value!r}"
        else:
            continue
        raise ConfigError(
            f"{path}: component '{name}' breaks its contract: attribute '{attribute}' {problem}; "
            f"it must be {rule.expected}"
        )
