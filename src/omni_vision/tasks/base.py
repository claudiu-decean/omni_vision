"""Task interface: a head on :class:`Features` with its own loss and metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

from torch import Tensor, nn
from torchmetrics import Metric

from omni_vision.core.contracts import check_weights
from omni_vision.core.errors import ConfigError
from omni_vision.core.types import Batch, Features, TaskOutput, TeacherOutput


class Task(nn.Module):
    """``name`` is the task key in config; ``requires`` lists the modalities it needs."""

    teacher: str | None = None  # set by distillation tasks
    # True: built with in_channels, bev_size and pc_range of the BEV map instead of dense_channels
    # and summary_channels of the neck.
    reads_bev: bool = False
    # True: built with in_channels and level_strides of the neck's feature levels instead. Such a
    # task trains the image encoder directly.
    reads_levels: bool = False
    # True: the task only helps training, so an exported model leaves it out.
    training_only: bool = False
    # Columns of the last axis of an exported output that hold angles, by output name.
    export_angles: Mapping[str, int] = MappingProxyType({})
    # Filled by update_epoch_metric() for each validation batch; its values are logged as
    # val/<task>/<name> once the epoch has ended, over all processes.
    epoch_metric: Metric | None

    def __init__(
        self,
        task_name: str,
        requires: Sequence[str],
        weight: float = 1.0,
        epoch_metric: Metric | None = None,
    ) -> None:
        super().__init__()
        if isinstance(requires, str):  # tuple("image") would be ("i", "m", ...)
            raise ConfigError(f"tasks.{task_name}.requires must be a list, got {requires!r}")
        check_weights(f"tasks.{task_name}", weight=weight)
        self.name = task_name
        self.requires: tuple[str, ...] = tuple(requires)
        self.weight = float(weight)
        self.epoch_metric = epoch_metric

    def forward(self, f: Features) -> TaskOutput:
        raise NotImplementedError

    def export_outputs(self, out: TaskOutput) -> dict[str, Tensor]:
        """What an exported model returns for this task. Default: all outputs."""
        return dict(out)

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
        """Validation metrics that are averaged over the batches. Every batch must give the same
        names, because several processes wait for each other at each one."""
        raise NotImplementedError

    def update_epoch_metric(self, out: TaskOutput, batch: Batch) -> None:
        """Add a validation batch to :attr:`epoch_metric`."""
