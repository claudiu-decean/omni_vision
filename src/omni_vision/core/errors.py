"""Exception types raised by omni-vision. Each message says what to do next."""

from __future__ import annotations

from collections.abc import Sequence


class OmniVisionError(Exception):
    """Base class for all omni-vision errors."""


class ConfigError(OmniVisionError, ValueError):
    """A configuration is malformed."""


class UnknownComponentError(ConfigError, KeyError):
    """A config names a component that is not registered."""

    def __init__(
        self, group: str, name: str, available: Sequence[str], *, group_known: bool = True
    ):
        self.group, self.name, self.available = group, name, list(available)
        if group_known:
            alts = ", ".join(self.available) or "<none registered>"
            msg = f"unknown {group} component '{name}'. Available: {alts}"
        else:
            msg = f"unknown component group '{group}'. Known groups: {', '.join(self.available)}"
        super().__init__(msg)

    def __str__(self) -> str:  # KeyError would otherwise repr() the message
        return str(self.args[0])


class MissingModalityError(OmniVisionError, KeyError):
    """A task needs a modality that is not in the batch."""

    def __init__(self, task: str, modality: str, present: Sequence[str]) -> None:
        self.task, self.modality = task, modality
        super().__init__(
            f"task '{task}' requires modality '{modality}', but the batch only has: "
            f"{', '.join(sorted(present)) or '<none>'}"
        )

    def __str__(self) -> str:
        return str(self.args[0])


class AcceleratorUnavailableError(OmniVisionError, RuntimeError):
    """The requested accelerator is not available on this machine."""


class TeacherAccessError(OmniVisionError, RuntimeError):
    """A teacher model could not be loaded (gated, no token, offline)."""


class DatasetNotFoundError(OmniVisionError, FileNotFoundError):
    """A dataset root is missing or has the wrong layout."""


class TeacherCacheMismatchError(OmniVisionError, ValueError):
    """The offline teacher cache does not match the current config."""
