"""``perspective_3d``: 3D boxes straight from the camera features, to train the image backbone."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
import torch.nn.functional as nnf
from torch import Tensor, nn
from torchvision.ops import sigmoid_focal_loss

from omni_vision.core.contracts import check_positive, check_weights
from omni_vision.core.errors import ConfigError
from omni_vision.core.registry import register
from omni_vision.core.types import EGO2IMG, IMAGE, Batch, Features, TaskOutput, TeacherOutput
from omni_vision.models.detection.perspective import (
    BACKGROUND,
    CameraBoxes,
    assign_points,
    boxes_in_cameras,
)
from omni_vision.tasks.base import Task
from omni_vision.tasks.labels import labeled_boxes, loss_divisor

PRIOR = 0.01  # score of every class at the start, because most points see no box
TYPICAL_LOG_DEPTH = 3.0  # about 20 m, where the depths start
CODE_DIM = 10
DEPTH, VELOCITY = 2, 8  # where they are in the code of a box


def _tower(channels: int, convs: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for _ in range(convs):
        layers += [nn.Conv2d(channels, channels, 3, padding=1), nn.GroupNorm(1, channels)]
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def _output(channels: int, start: Sequence[float]) -> nn.Conv2d:
    """One channel for each value of ``start``, which it gives everywhere at first."""
    conv = nn.Conv2d(channels, len(start), 3, padding=1)
    nn.init.normal_(conv.weight, std=0.01)
    conv.bias = nn.Parameter(torch.tensor(start))
    return conv


@register("task", "perspective_3d")
class Perspective3DTask(Task):
    """The perspective supervision of BEVFormer v2, with a head like that of FCOS3D.

    The loss of a detector reaches the image backbone only through the BEV. This head predicts
    boxes at each point of the camera features, so the backbone learns from them directly. It is
    only for training: its boxes are not detections.

    ``loss`` is ``class_weight`` times the focal loss, plus ``box_weight`` times the L1 loss of
    the box code, plus the loss of the center-ness. An unknown velocity is not trained.
    """

    reads_levels = True
    training_only = True

    def __init__(
        self,
        *,
        task_name: str,
        in_channels: int,
        level_strides: Sequence[int],
        num_classes: int = 10,
        requires: Sequence[str] = (IMAGE, EGO2IMG),
        weight: float = 1.0,
        num_convs: int = 2,
        extent_limits: Sequence[float] = (48, 96, 192),
        class_weight: float = 1.0,
        box_weight: float = 1.0,
        velocity_weight: float = 0.05,
    ) -> None:
        super().__init__(task_name, requires, weight)
        path = f"tasks.{task_name}"
        check_positive(path, num_classes=num_classes, num_convs=num_convs)
        check_weights(
            path, class_weight=class_weight, box_weight=box_weight, velocity_weight=velocity_weight
        )
        limits = [float(limit) for limit in extent_limits]
        if len(limits) != len(level_strides) - 1 or limits != sorted(set(limits)):
            raise ConfigError(
                f"{path}.extent_limits must be {len(level_strides) - 1} ascending numbers, one "
                f"between each two levels of the neck, got {list(extent_limits)}"
            )
        self.weights = {"cls": class_weight, "box": box_weight, "velocity": velocity_weight}
        self.num_classes, self.extent_limits = num_classes, limits
        self.level_strides = tuple(level_strides)
        self.class_tower = _tower(in_channels, num_convs)
        self.box_tower = _tower(in_channels, num_convs)
        self.scores = _output(in_channels, [-math.log((1 - PRIOR) / PRIOR)] * num_classes)
        code = [TYPICAL_LOG_DEPTH if i == DEPTH else 0.0 for i in range(CODE_DIM)]
        self.boxes = _output(in_channels, code)
        self.centerness = _output(in_channels, [0.0])

    def _points(self, levels: Sequence[Tensor]) -> dict[str, Tensor]:
        """The centers of all feature cells in pixels, whose own centers are whole numbers."""
        points, strides, index = [], [], []
        for i, (level, stride) in enumerate(zip(levels, self.level_strides, strict=True)):
            rows, columns = (torch.arange(n, device=level.device) for n in level.shape[-2:])
            y, x = torch.meshgrid(rows, columns, indexing="ij")
            points.append((torch.stack([x, y], -1).flatten(0, 1) + 0.5) * stride - 0.5)
            strides.append(torch.full_like(x, stride).flatten())
            index.append(torch.full_like(x, i).flatten())
        places = {"points": points, "strides": strides, "levels": index}
        return {name: torch.cat(parts) for name, parts in places.items()}

    def forward(self, f: Features) -> TaskOutput:
        """For ``I`` images and ``L`` points: ``logits`` ``[I, L, classes]``, ``boxes``
        ``[I, L, 10]`` and ``centerness`` ``[I, L]``, with the place of each point."""
        logits, boxes, centerness = [], [], []
        for level in f.levels:
            found = self.box_tower(level)
            logits.append(self.scores(self.class_tower(level)).flatten(2))
            boxes.append(self.boxes(found).flatten(2))
            centerness.append(self.centerness(found).flatten(1))
        return {
            "logits": torch.cat(logits, -1).transpose(1, 2),
            "boxes": torch.cat(boxes, -1).transpose(1, 2),
            "centerness": torch.cat(centerness, -1),
            **self._points(f.levels),
        }

    def targets(self, batch: Batch, teachers: Mapping[str, TeacherOutput]) -> list[CameraBoxes]:
        """The boxes that each image of the current frame sees, in the order of the features."""
        height, width = batch[IMAGE].shape[-2:]
        found = []
        samples = labeled_boxes(batch, self.name, self.num_classes)
        for (boxes, labels), ego2img in zip(samples, batch[EGO2IMG][:, -1], strict=True):
            found += boxes_in_cameras(boxes, labels, ego2img, (height, width))
        return found

    def loss(self, out: TaskOutput, target: list[CameraBoxes]) -> dict[str, Tensor]:
        places = (out["points"], out["strides"], out["levels"])
        assigned = [assign_points(camera, *places, self.extent_limits) for camera in target]
        labels = torch.stack([a.labels for a in assigned])
        found = labels != BACKGROUND
        divisor = loss_divisor(int(found.sum()), labels.device)

        logits = out["logits"].float()
        wanted = nnf.one_hot(labels + 1, self.num_classes + 1)[..., 1:].to(logits)
        cls = sigmoid_focal_loss(logits, wanted, alpha=0.25, gamma=2.0, reduction="sum") / divisor

        # Without any box, these are zeros that still reach the parameters, which DDP needs.
        truth = torch.stack([a.boxes for a in assigned])[found]
        known = truth.isfinite()
        error = (out["boxes"][found].float() - truth.where(known, 0.0)).abs() * known
        box = error[:, :VELOCITY].sum() + self.weights["velocity"] * error[:, VELOCITY:].sum()
        box = box / divisor
        centerness = nnf.binary_cross_entropy_with_logits(
            out["centerness"][found].float(),
            torch.stack([a.centerness for a in assigned])[found],
            reduction="sum",
        )
        centerness = centerness / divisor
        total = self.weights["cls"] * cls + self.weights["box"] * box + centerness
        return {"loss": total, "cls": cls, "box": box, "centerness": centerness}

    def metrics(self, out: TaskOutput, target: list[CameraBoxes]) -> dict[str, Tensor]:
        """None: the boxes of this head are not used."""
        return {}
