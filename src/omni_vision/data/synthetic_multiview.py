"""``synthetic_multiview``: a ring of cameras around the car that sees colored boxes.

It has the format of ``nuscenes_multiview`` but needs no download. Every box is drawn as a patch in
its class color at its projected position, so a detector can really learn from it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import Dataset

from omni_vision.core.boxes import BOX_DIM, DETECTION_CLASSES, box_corners
from omni_vision.core.errors import ConfigError
from omni_vision.core.geometry import ego_to_image, invert_rigid, project, rigid_transform
from omni_vision.core.registry import register
from omni_vision.core.types import (
    BOXES_3D,
    EGO2IMG,
    EGO_MOTION,
    HISTORY_VALID,
    IMAGE,
    LABELS_3D,
    META,
)

FRAME_SECONDS = 0.5
CAMERA_HEIGHT = 1.5
SPEED = 4.0  # of the car, in m/s along its x axis
SCENE_LENGTH = 4  # every fourth sample starts a scene and has no history
SIZES = ((1.9, 4.6, 1.7), (0.7, 0.7, 1.8), (2.5, 7.0, 2.8))  # w, l, h of the classes, in turn


@register("dataset", "synthetic_multiview")
class SyntheticMultiviewDataset(Dataset[dict[str, Any]]):
    """Each sample is generated from ``(seed, split, index)``, so it is identical every epoch."""

    def __init__(
        self,
        split: str = "train",
        num_train: int = 32,
        num_val: int = 8,
        cameras: int = 3,
        image_size: Sequence[int] = (64, 128),
        history: Sequence[int] = (-1,),
        num_classes: int = 3,
        max_boxes: int = 4,
        max_distance: float = 20.0,
        augment: bool = False,
        seed: int = 0,
    ) -> None:
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        if cameras < 3:
            raise ConfigError(f"data.cameras must be at least 3 to see all around, got {cameras}")
        if any(offset >= 0 for offset in history):
            raise ConfigError(f"data.history must list negative offsets, got {list(history)}")
        if not 1 <= num_classes <= len(DETECTION_CLASSES):
            raise ConfigError(f"data.num_classes must be 1-{len(DETECTION_CLASSES)}")
        self.split, self.seed, self.n = split, seed, num_train if split == "train" else num_val
        self.h, self.w = int(image_size[0]), int(image_size[1])
        self.history = sorted(int(offset) for offset in history)
        self.num_classes, self.max_boxes, self.max_distance = num_classes, max_boxes, max_distance
        self.colors = torch.rand(
            len(DETECTION_CLASSES), 3, generator=torch.Generator().manual_seed(1)
        )
        self.ego2img = self._cameras(cameras)

    def _cameras(self, count: int) -> Tensor:
        # Each camera covers a little more than its share of the circle.
        focal = self.w / 2 / math.tan(min(math.pi / count * 1.1, math.radians(75)))
        k = [[focal, 0.0, (self.w - 1) / 2], [0.0, focal, (self.h - 1) / 2], [0.0, 0.0, 1.0]]
        identity = torch.eye(4, dtype=torch.float64)
        matrices = []
        for i in range(count):
            c, s = (f(-math.pi / count * i) / 2 for f in (math.cos, math.sin))
            matrices.append(
                ego_to_image(
                    intrinsics=k,
                    ego_from_camera=rigid_transform(
                        [c + s, -c - s, c - s, s - c], [0.0, 0.0, CAMERA_HEIGHT]
                    ),
                    global_from_ego=identity,
                    global_from_reference=identity,
                    image=identity,
                )
            )
        return torch.stack(matrices).float()

    def __len__(self) -> int:
        return self.n

    def meta(self, i: int) -> dict[str, Any]:
        return {
            "sample_token": f"synthetic-{self.split}-{i}",
            "scene_token": f"synthetic-{self.split}-scene-{i // SCENE_LENGTH}",
            "cameras": [f"CAM_{c}" for c in range(len(self.ego2img))],
            "global_from_ego": torch.eye(4).tolist(),
        }

    def _boxes(self, g: torch.Generator) -> tuple[Tensor, Tensor]:
        count = int(torch.randint(1, self.max_boxes + 1, (), generator=g))
        labels = torch.randint(self.num_classes, (count,), generator=g)
        size = torch.tensor([SIZES[int(c) % len(SIZES)] for c in labels])
        distance = 5 + (self.max_distance - 5) * torch.rand(count, generator=g)
        angle, yaw = (2 * math.pi * torch.rand(2, count, generator=g) - math.pi).unbind()
        speed = 3 * torch.rand(count, generator=g)
        boxes = torch.zeros(count, BOX_DIM)
        boxes[:, 0], boxes[:, 1] = distance * angle.cos(), distance * angle.sin()
        boxes[:, 2], boxes[:, 3:6], boxes[:, 6] = size[:, 2] / 2, size, yaw
        boxes[:, 7], boxes[:, 8] = speed * yaw.cos(), speed * yaw.sin()
        return boxes, labels

    def _render(self, boxes: Tensor, labels: Tensor, noise: torch.Generator) -> Tensor:
        """Images ``[N, 3, H, W]`` with far boxes behind near ones."""
        images = 0.1 * torch.rand(len(self.ego2img), 3, self.h, self.w, generator=noise)
        corners = box_corners(boxes)
        for image, matrix in zip(images, self.ego2img, strict=True):
            for b in boxes[:, :2].norm(dim=1).argsort(descending=True).tolist():
                pixels, depth = project(corners[b], matrix)
                if depth.min() < 0.5:
                    continue
                x0, y0 = pixels.amin(0).round().long().clamp(min=0).tolist()
                x1, y1 = (pixels.amax(0).round().long() + 1).clamp(min=0).tolist()
                shade = 1 - 0.5 * float(depth.mean()) / (2 * self.max_distance)
                image[:, y0:y1, x0:x1] = shade * self.colors[labels[b], :, None, None]
        return images

    def __getitem__(self, i: int) -> dict[str, Any]:
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + (self.split == "val") * 7919 + i)
        boxes, labels = self._boxes(g)
        images, motions, valid = [], [], []
        for offset in self.history:
            exists = i % SCENE_LENGTH + offset >= 0
            seconds = offset * FRAME_SECONDS if exists else 0.0
            # The pose of the car then, seen from the car now.
            then = rigid_transform([1.0, 0.0, 0.0, 0.0], [SPEED * seconds, 0.0, 0.0])
            motion = invert_rigid(then).float()
            moved = boxes.clone()
            moved[:, :2] += seconds * boxes[:, 7:] + motion[:2, 3]
            images.append(self._render(moved, labels, g))
            motions.append(motion)
            valid.append(exists)
        images.append(self._render(boxes, labels, g))
        return {
            IMAGE: torch.stack(images),
            EGO2IMG: self.ego2img.expand(len(images), -1, -1, -1).clone(),
            EGO_MOTION: torch.stack(motions) if motions else torch.zeros(0, 4, 4),
            HISTORY_VALID: torch.tensor(valid, dtype=torch.bool),
            BOXES_3D: boxes,
            LABELS_3D: labels,
            META: self.meta(i),
        }
