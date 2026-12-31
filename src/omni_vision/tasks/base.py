"""Task interface: a head on :class:`Features` with its own loss and metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from torch import Tensor, nn

from omni_vision.core.contracts import check_weights
from omni_vision.core.errors import ConfigError
from omni_vision.core.types import Batch, Features, TaskOutput, TeacherOutput


class Task(nn.Module):
    """``name`` is the task key in config; ``requires`` lists the modalities it needs."""

    teacher: str | None = None  # set by distillation tasks
    # True: built with in_channels, bev_size and pc_range of the BEV map instead of dense_channels
    # and summary_channels of the neck.
    reads_bev: bool = False

    def __init__(self, task_name: str, requires: Sequence[str], weight: float = 1.0) -> None:
        super().__init__()
        if isinstance(requires, str):  # tuple("image") would be ("i", "m", ...)
            raise ConfigError(f"tasks.{task_name}.requires must be a list, got {requires!r}")
        check_weights(f"tasks.{task_name}", weight=weight)
        self.name = task_name
        self.requires: tuple[str, ...] = tuple(requires)
        self.weight = float(weight)

    def forward(self, f: Features) -> TaskOutput:
        raise NotImplementedError

    def targets(self, batch: Batch, teachers: Mapping[str, TeacherOutput]) -> Any:
        """What :meth:`loss` and :meth:`metrics` compare the output with. Default: the teacher's
        features. Tasks that learn from labels read them from ``batch`` instead."""
        if self.teacher is None:
            raise ConfigError(f"tasks.{self.name} has no teacher and does not define targets()")
        return teachers[self.teacher]

    def loss(self, out: TaskOutput, target: Any) -> dict[str, Tensor]:
        """Returns ``{"loss": scalar, <component>: scalar, ...}``."""
        raise NotImplementedError

    def metrics(self, out: TaskOutput, target: Any) -> dict[str, Tensor]:
        raise NotImplementedError
