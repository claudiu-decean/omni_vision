"""``detect_3d``: 3D boxes from the BEV map, trained on labeled boxes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor
from torchvision.ops import sigmoid_focal_loss

from omni_vision.core.boxes import decode_boxes, encode_boxes
from omni_vision.core.contracts import check_positive, check_weights
from omni_vision.core.errors import ConfigError
from omni_vision.core.registry import build, register
from omni_vision.core.types import (
    BOXES_3D,
    EGO2IMG,
    IMAGE,
    LABELS_3D,
    Batch,
    Features,
    TaskOutput,
    TeacherOutput,
)
from omni_vision.tasks.base import Task

VELOCITY = 8  # encoded boxes from here on

Target = dict[str, list[Tensor]]  # "labels" [G] and encoded "boxes" [G, 10] of each sample


def _divisor(boxes: int, device: torch.device) -> Tensor:
    """The number of boxes, averaged over the processes so that all of them scale alike."""
    count = torch.tensor(float(boxes), device=device)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(count)
        count = count / torch.distributed.get_world_size()
    return count.clamp(min=1)


@register("task", "detect_3d")
class Detect3DTask(Task):
    """Matches each layer's predictions to the labeled boxes, one to one.

    ``loss`` is the sum over the layers of ``class_weight`` times the focal loss plus
    ``box_weight`` times the L1 loss of the encoded boxes. ``cls`` and ``box`` are those of the
    last layer, and ``aux`` is the weighted loss of the others. An unknown velocity is not trained.
    ``metric`` scores the detections of the last layer over a validation epoch.
    """

    reads_bev = True

    def __init__(
        self,
        *,
        task_name: str,
        in_channels: int,
        bev_size: Sequence[int],
        pc_range: Sequence[float],
        head: Mapping[str, Any],
        matcher: Mapping[str, Any],
        num_classes: int = 10,
        requires: Sequence[str] = (IMAGE, EGO2IMG),
        weight: float = 1.0,
        class_weight: float = 2.0,
        box_weight: float = 0.25,
        velocity_weight: float = 0.2,
        metric: Mapping[str, Any] | None = None,
        max_detections: int = 300,
    ) -> None:
        path = f"tasks.{task_name}"
        epoch_metric = build("metric", metric, path=f"{path}.metric") if metric else None
        super().__init__(task_name, requires, weight, epoch_metric)
        check_positive(path, num_classes=num_classes, max_detections=max_detections)
        self.max_detections = max_detections
        check_weights(
            path, class_weight=class_weight, box_weight=box_weight, velocity_weight=velocity_weight
        )
        self.weights = {"cls": class_weight, "box": box_weight, "velocity": velocity_weight}
        self.num_classes = num_classes
        self.pc_range = tuple(pc_range)
        self.head = build(
            "head",
            head,
            path=f"{path}.head",
            in_channels=in_channels,
            bev_size=bev_size,
            pc_range=pc_range,
            num_classes=num_classes,
        )
        self.matcher = build("matcher", matcher, path=f"{path}.matcher")

    def forward(self, f: Features) -> TaskOutput:
        out: TaskOutput = self.head(f.bev)
        return out

    def targets(self, batch: Batch, teachers: Mapping[str, TeacherOutput]) -> Target:
        """The labeled boxes whose center is inside the BEV."""
        for key in (BOXES_3D, LABELS_3D):
            if key not in batch:
                raise ConfigError(f"tasks.{self.name} needs '{key}', which the data does not have")
        target: Target = {"labels": [], "boxes": []}
        x0, y0, _, x1, y1, _ = self.pc_range
        for boxes, labels in zip(batch[BOXES_3D], batch[LABELS_3D], strict=True):
            unknown = labels[(labels < 0) | (labels >= self.num_classes)]
            if len(unknown):
                raise ValueError(
                    f"tasks.{self.name}.num_classes is {self.num_classes}, "
                    f"but the data has the label {int(unknown[0])}"
                )
            x, y = boxes[:, 0], boxes[:, 1]
            inside = (x > x0) & (x < x1) & (y > y0) & (y < y1)
            target["labels"].append(labels[inside])
            target["boxes"].append(encode_boxes(boxes[inside]))
        return target

    def _match(self, out: TaskOutput, target: Target, layer: int) -> list[tuple[Tensor, Tensor]]:
        logits, boxes = out["logits"][layer], out["boxes"][layer]
        return [
            self.matcher(*sample)
            for sample in zip(logits, boxes, target["labels"], target["boxes"], strict=True)
        ]

    def _layer_loss(
        self, out: TaskOutput, target: Target, layer: int, divisor: Tensor
    ) -> tuple[Tensor, Tensor]:
        logits, boxes = out["logits"][layer].float(), out["boxes"][layer].float()
        wanted = torch.zeros_like(logits)
        errors = []
        for i, (queries, objects) in enumerate(self._match(out, target, layer)):
            wanted[i, queries, target["labels"][i][objects]] = 1
            truth = target["boxes"][i][objects]
            known = truth.isfinite()
            error = (boxes[i, queries] - truth.where(known, 0.0)).abs() * known
            errors += [error[:, :VELOCITY], self.weights["velocity"] * error[:, VELOCITY:]]
        cls = sigmoid_focal_loss(logits, wanted, alpha=0.25, gamma=2.0, reduction="sum")
        # Without any box, this is a zero that still reaches the parameters, which DDP needs.
        box = torch.stack([e.sum() for e in errors]).sum()
        return cls / divisor, box / divisor

    def loss(self, out: TaskOutput, target: Target) -> dict[str, Tensor]:
        divisor = _divisor(sum(map(len, target["labels"])), out["logits"].device)
        total = []
        for layer in range(len(out["logits"])):
            cls, box = self._layer_loss(out, target, layer, divisor)
            total.append(self.weights["cls"] * cls + self.weights["box"] * box)
        aux = torch.stack(total).sum() - total[-1]
        return {"loss": aux + total[-1], "cls": cls, "box": box, "aux": aux}

    def metrics(self, out: TaskOutput, target: Target) -> dict[str, Tensor]:
        """None per batch: average precision needs the detections of all samples."""
        return {}

    def detections(self, out: TaskOutput) -> list[dict[str, Tensor]]:
        """The best ``max_detections`` pairs of a query and a class of each sample."""
        scores = out["logits"][-1].float().sigmoid()
        boxes = decode_boxes(out["boxes"][-1].float())
        found = []
        for score, box in zip(scores, boxes, strict=True):
            best, index = score.flatten().topk(min(self.max_detections, score.numel()))
            query = index // self.num_classes
            found.append({"scores": best, "labels": index % self.num_classes, "boxes": box[query]})
        return found

    @torch.no_grad()
    def update_epoch_metric(self, out: TaskOutput, batch: Batch) -> None:
        if self.epoch_metric is not None:
            truth = [
                {"boxes": boxes, "labels": labels}
                for boxes, labels in zip(batch[BOXES_3D], batch[LABELS_3D], strict=True)
            ]
            self.epoch_metric.update(self.detections(out), truth)
