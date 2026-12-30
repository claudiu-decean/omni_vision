"""Components that only tests register."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor, nn

from omni_vision.core.types import Batch, Features, TaskOutput, TeacherOutput
from omni_vision.tasks.base import Task


class MeanTask(Task):
    """A task without a teacher: its target comes from the batch."""

    def __init__(self, requires: Sequence[str] = ("image",), **_: Any) -> None:
        super().__init__("mean", requires)
        self.scale = nn.Parameter(torch.zeros(()))

    def forward(self, f: Features) -> TaskOutput:
        return {"mean": self.scale * f.summary.mean(dim=1)}

    def targets(self, batch: Batch, teachers: Mapping[str, TeacherOutput]) -> Tensor:
        target: Tensor = batch["image"].mean(dim=(1, 2, 3))
        return target

    def loss(self, out: TaskOutput, target: Tensor) -> dict[str, Tensor]:
        return {"loss": (out["mean"] - target).square().mean()}

    def metrics(self, out: TaskOutput, target: Tensor) -> dict[str, Tensor]:
        return {}
