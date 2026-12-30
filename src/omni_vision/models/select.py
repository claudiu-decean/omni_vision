"""Pick parts of the student by their module path, for ``freeze`` and ``init.modules``."""

from __future__ import annotations

from collections.abc import Sequence

from torch import nn

from omni_vision.core.errors import ConfigError


def select_modules(model: nn.Module, names: Sequence[str], *, key: str) -> dict[str, nn.Module]:
    """The modules at ``names``, such as ``encoders.image``; ``key`` is named in the error."""
    modules = dict(model.named_modules())
    del modules[""]  # the model itself
    unknown = [n for n in names if n not in modules]
    if unknown:
        parts = [
            f"{n}.{child}" if isinstance(m, nn.ModuleDict) else n
            for n, m in model.named_children()
            for child in (m if isinstance(m, nn.ModuleDict) else [n])
        ]
        raise ConfigError(
            f"{key}: the model has no module {', '.join(map(repr, unknown))}. "
            f"Available: {', '.join(parts)}, and the modules inside them"
        )
    return {n: modules[n] for n in names}
