"""Task interface: a head on :class:`Features` with its own loss and metrics."""

from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor, nn

from omni_vision.core.types import Features, TaskOutput, TeacherOutput


class Task(nn.Module):
    """``name`` is the task key in config; ``requires`` lists the modalities it needs."""

    def __init__(self, task_name: str, requires: Sequence[str], weight: float = 1.0) -> None:
        super().__init__()
        self.name = task_name
        self.requires: tuple[str, ...] = tuple(requires)
        self.weight = float(weight)

    def forward(self, f: Features) -> TaskOutput:
        raise NotImplementedError

    def loss(self, out: TaskOutput, target: TeacherOutput) -> dict[str, Tensor]:
        """Returns ``{"loss": scalar, <component>: scalar, ...}``."""
        raise NotImplementedError

    def metrics(self, out: TaskOutput, target: TeacherOutput) -> dict[str, Tensor]:
        raise NotImplementedError
