"""Exception types raised by omni-vision. Each message says what to do next."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


class OmniVisionError(Exception):
    """Base class for all omni-vision errors."""


class ConfigError(OmniVisionError, ValueError):
    """A configuration is malformed."""


class UnknownComponentError(ConfigError, KeyError):
    """A config names a component that is not registered."""

    def __init__(
        self,
        group: str,
        name: str,
        available: Sequence[str],
        *,
        group_known: bool = True,
        path: str | None = None,
    ) -> None:
        self.group, self.name, self.available = group, name, list(available)
        self.group_known, self.path = group_known, path
        if group_known:
            alts = ", ".join(self.available) or "<none registered>"
            msg = f"unknown {group} component '{name}'. Available: {alts}"
        else:
            msg = f"unknown component group '{group}'. Known groups: {', '.join(self.available)}"
        if path and group_known:
            msg = f"{path}.name: {msg}"
        super().__init__(msg)

    def __str__(self) -> str:  # KeyError would otherwise repr() the message
        return str(self.args[0])

    def __reduce__(self) -> tuple[Any, ...]:  # keep the type across DataLoader workers / DDP
        return (
            _rebuild_unknown,
            (self.group, self.name, self.available, self.group_known, self.path),
        )


class MissingModalityError(OmniVisionError, KeyError):
    """A task needs a modality that is not in the batch."""

    def __init__(self, task: str, modality: str, present: Sequence[str]) -> None:
        self.task, self.modality, self.present = task, modality, list(present)
        super().__init__(
            f"task '{task}' requires modality '{modality}', but the batch only has: "
            f"{', '.join(sorted(present)) or '<none>'}"
        )

    def __str__(self) -> str:
        return str(self.args[0])

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.task, self.modality, self.present))


class AcceleratorUnavailableError(OmniVisionError, RuntimeError):
    """The requested accelerator is not available on this machine."""


class TeacherAccessError(OmniVisionError, RuntimeError):
    """A teacher model could not be loaded (gated, no token, offline)."""


class DatasetNotFoundError(OmniVisionError, FileNotFoundError):
    """A dataset root is missing or has the wrong layout."""


class TeacherCacheMismatchError(OmniVisionError, ValueError):
    """The offline teacher cache does not match the current config."""


class StageFailedError(OmniVisionError, RuntimeError):
    """A stage of a pipeline did not finish."""


class ExportParityError(OmniVisionError, RuntimeError):
    """An exported model's outputs do not match PyTorch."""


def _rebuild_unknown(
    group: str, name: str, available: list[str], group_known: bool, path: str | None
) -> UnknownComponentError:
    return UnknownComponentError(group, name, available, group_known=group_known, path=path)
