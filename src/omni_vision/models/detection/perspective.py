"""Training targets for a 3D detection head on the camera features, as in FCOS3D.

They come from the labeled 3D boxes, so no 2D labels are needed. An image does not show where its
camera points, so angles and velocities are relative to the ray from the camera to the box: a box
that looks the same has the same target in every camera.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from omni_vision.core.boxes import box_corners
from omni_vision.core.geometry import focal_length, project

BACKGROUND = -1
NEAR = 0.1  # meters in front of the camera; nothing closer is projected
REFERENCE_FOCAL = 500.0  # pixels; the depth target is the one of a camera with this focal length
CENTERNESS_DECAY = 2.5 / math.sqrt(2)  # per cell


@dataclass
class CameraBoxes:
    """The boxes that one camera sees. The center can be just outside the image."""

    labels: Tensor  # [G]
    centers: Tensor  # [G, 2]: the projected 3D center in pixels
    extents: Tensor  # [G]: from there to the farthest side of the 2D box, in pixels
    # [G, 8]: log depth, log w, log l, log h, sin yaw, cos yaw, and the velocity along the ray and
    # to its left
    boxes: Tensor


@dataclass
class PointTargets:
    """What the head should give at each of ``L`` feature points."""

    labels: Tensor  # [L], BACKGROUND where there is no box
    boxes: Tensor  # [L, 10]: offset to the center in cells (x, y), then CameraBoxes.boxes
    centerness: Tensor  # [L]: 1 at the projected center, less further away


def _camera_positions(ego2img: Tensor) -> Tensor:
    """``[N, 3]`` in the ego frame: the point that each ``[N, 4, 4]`` matrix maps to depth 0."""
    inverse = torch.linalg.inv(ego2img[:, :3, :3])
    positions: Tensor = -(inverse @ ego2img[:, :3, 3:]).squeeze(-1)
    return positions


def boxes_in_cameras(
    boxes: Tensor, labels: Tensor, ego2img: Tensor, image_size: tuple[int, int]
) -> list[CameraBoxes]:
    """Project the ``[G, 9]`` boxes of a sample into its ``N`` cameras (``ego2img``: [N, 4, 4])."""
    with torch.autocast(boxes.device.type, enabled=False):
        boxes, ego2img = boxes.float(), ego2img.float()
        height, width = image_size
        centers, depth = project(boxes[:, :3], ego2img)
        x, y = centers.unbind(-1)
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)

        corners, corner_depth = project(box_corners(boxes).flatten(0, 1), ego2img)
        corners = corners.reshape(len(ego2img), len(boxes), 8, 2)
        limit = corners.new_tensor([width, height])
        corners = corners.clamp(min=corners.new_zeros(2), max=limit)
        extents = (corners - centers.unsqueeze(2)).abs().flatten(2).amax(-1)
        # A box that reaches behind the camera has no 2D box; it fills the image.
        whole = (corner_depth.reshape(len(ego2img), len(boxes), 8) > NEAR).all(-1)
        visible = (corners.amax(2) > corners.amin(2)).all(-1)  # some of the 2D box is inside
        seen = (depth > NEAR) & (inside | (whole & visible))
        extents = extents.where(whole, float(max(image_size)))

        ray = boxes[None, :, :2] - _camera_positions(ego2img)[:, None, :2]
        azimuth = torch.atan2(ray[..., 1], ray[..., 0])
        yaw = boxes[:, 6] - azimuth
        sin, cos = azimuth.sin(), azimuth.cos()
        vx, vy = boxes[:, 7], boxes[:, 8]
        scale = REFERENCE_FOCAL / focal_length(ego2img).unsqueeze(-1)
        sizes = boxes[:, 3:6].log().expand(len(ego2img), -1, -1)
        rest = [yaw.sin(), yaw.cos(), vx * cos + vy * sin, vy * cos - vx * sin]
        encoded = torch.cat(
            [(depth.clamp(min=NEAR) * scale).log().unsqueeze(-1), sizes, torch.stack(rest, -1)], -1
        )
    return [
        CameraBoxes(labels[mask], centers[n, mask], extents[n, mask], encoded[n, mask])
        for n, mask in enumerate(seen)
    ]


def assign_points(
    camera: CameraBoxes,
    points: Tensor,
    strides: Tensor,
    levels: Tensor,
    extent_limits: Sequence[float],
    radius: float = 1.5,
) -> PointTargets:
    """Give each feature point the closest box center within ``radius`` cells, if there is one.

    ``points`` are pixels ``[L, 2]``, ``strides`` and ``levels`` are those of their feature map.
    Pixel centers are whole numbers, so cell ``i`` of a map is at ``(i + 0.5) * stride - 0.5``.
    ``extent_limits`` are ascending and split the boxes over the levels by size: level ``i``
    learns the boxes with an extent from limit ``i - 1`` up to limit ``i``.
    """
    if not len(camera.labels):
        return PointTargets(
            labels=torch.full_like(levels, BACKGROUND),
            boxes=points.new_zeros(len(points), 2 + camera.boxes.shape[-1]),
            centerness=points.new_zeros(len(points)),
        )
    offsets = (camera.centers - points[:, None]) / strides[:, None, None]  # [L, G, 2], in cells
    limits = camera.extents.new_tensor(list(extent_limits))
    level = torch.bucketize(camera.extents, limits, right=True)
    possible = (offsets.abs().amax(-1) < radius) & (level == levels[:, None])
    distance, box = torch.linalg.vector_norm(offsets, dim=-1).where(possible, torch.inf).min(1)
    found = distance.isfinite()
    offset = offsets[torch.arange(len(points), device=points.device), box]
    return PointTargets(
        labels=camera.labels[box].where(found, BACKGROUND),
        boxes=torch.cat([offset, camera.boxes[box]], -1).where(found[:, None], 0.0),
        centerness=(-CENTERNESS_DECAY * distance).exp(),  # 0 where the distance is infinite
    )
