"""Contracts of exchangeable components, checked when the model is built.

A contract lists the attributes that other parts of the model read. Components are checked by
these attributes, not by class, so any registered ``nn.Module`` that has them can be used.
"""

from __future__ import annotations

import math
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


def _is_range(value: Any) -> bool:
    return (
        isinstance(value, list | tuple)
        and len(value) == 6
        and all(isinstance(v, int | float) and math.isfinite(v) for v in value)
        and all(low < high for low, high in zip(value[:3], value[3:], strict=True))
    )


_SIZE = Attribute("a positive int", _is_size)

ENCODER: Contract = {
    "modality": Attribute("the batch key it reads", lambda v: isinstance(v, str)),
}
EXTRA_ENCODER: Contract = {"out_channels": _SIZE}  # modalities that are fused into the image map
IMAGE_ENCODER: Contract = {
    "channels": Attribute("the channels of its four output maps", _is_pyramid),
    "strides": Attribute(
        f"{list(PYRAMID_STRIDES)}, the strides of its output maps",
        lambda v: _is_pyramid(v) and tuple(v) == PYRAMID_STRIDES,
    ),
}
NECK: Contract = {"out_channels": _SIZE, "summary_channels": _SIZE}
MULTILEVEL_NECK: Contract = {
    "level_strides": Attribute(
        "the strides of its feature levels, which model.bev_encoder and some tasks read",
        lambda v: isinstance(v, list | tuple) and len(v) > 0 and all(map(_is_size, v)),
    ),
}
BEV_ENCODER: Contract = {
    "out_channels": _SIZE,
    "bev_size": Attribute(
        "a list or tuple of two positive ints (rows, columns)",
        lambda v: isinstance(v, list | tuple) and len(v) == 2 and all(map(_is_size, v)),
    ),
    "pc_range": Attribute(
        "a list or tuple (x0, y0, z0, x1, y1, z1) of finite numbers, each start below its end",
        _is_range,
    ),
}
TEMPORAL: Contract = {"out_channels": _SIZE}
_METHOD = Attribute("a method", callable)
TASK: Contract = {
    "requires": Attribute("the batch keys it needs", lambda v: isinstance(v, list | tuple)),
    "weight": Attribute("a number", lambda v: isinstance(v, int | float)),
    "teacher": Attribute("a teacher name or None", lambda v: v is None or isinstance(v, str)),
    "targets": _METHOD,
    "loss": _METHOD,
    "metrics": _METHOD,
}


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


def check_positive(path: str, **counts: Any) -> None:
    """Raise ``ConfigError`` naming the first setting that is not a positive int."""
    for name, value in counts.items():
        if not _is_size(value) or isinstance(value, bool):
            raise ConfigError(f"{path}.{name} must be a positive int, got {value!r}")


def check_weights(path: str, **weights: Any) -> None:
    """Raise ``ConfigError`` naming the first weight that is not a finite number from 0 on."""
    for name, value in weights.items():
        number = isinstance(value, int | float) and not isinstance(value, bool)
        if not number or not math.isfinite(value) or value < 0:
            raise ConfigError(f"{path}.{name} must be a number that is not negative, got {value!r}")
