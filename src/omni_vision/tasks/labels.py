"""What the tasks that learn from labeled boxes share."""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import Tensor

from omni_vision.core.errors import ConfigError
from omni_vision.core.types import BOXES_3D, LABELS_3D, Batch


def labeled_boxes(batch: Batch, task: str, num_classes: int) -> Iterator[tuple[Tensor, Tensor]]:
    """Boxes ``[G, 9]`` and labels ``[G]`` of each sample. Every label must be a known class."""
    for key in (BOXES_3D, LABELS_3D):
        if key not in batch:
            raise ConfigError(f"tasks.{task} needs '{key}', which the data does not have")
    for boxes, labels in zip(batch[BOXES_3D], batch[LABELS_3D], strict=True):
        unknown = labels[(labels < 0) | (labels >= num_classes)]
        if len(unknown):
            raise ValueError(
                f"tasks.{task}.num_classes is {num_classes}, "
                f"but the data has the label {int(unknown[0])}"
            )
        yield boxes, labels


def loss_divisor(count: int, device: torch.device) -> Tensor:
    """``count``, averaged over the processes so that all of them scale alike; at least 1."""
    mean = torch.tensor(float(count), device=device)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(mean)
        mean = mean / torch.distributed.get_world_size()
    return mean.clamp(min=1)
