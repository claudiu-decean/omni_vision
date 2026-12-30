"""3D boxes and the nuScenes detection classes.

A box is ``x, y, z, w, l, h, yaw, vx, vy`` in the ego frame: center and size in meters (nuScenes
order: width, length, height), heading in radians from x towards y, velocity in m/s. An unknown
velocity is NaN.
"""

from __future__ import annotations

import torch
from torch import Tensor

BOX_DIM = 9
ENCODED_DIM = 10

DETECTION_CLASSES = (
    "car",
    "truck",
    "bus",
    "trailer",
    "construction_vehicle",
    "pedestrian",
    "motorcycle",
    "bicycle",
    "traffic_cone",
    "barrier",
)
# As category_to_detection_name in nuscenes-devkit. Other categories are not detected.
_CATEGORIES = {
    "vehicle.car": "car",
    "vehicle.truck": "truck",
    "vehicle.bus.bendy": "bus",
    "vehicle.bus.rigid": "bus",
    "vehicle.trailer": "trailer",
    "vehicle.construction": "construction_vehicle",
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
    "vehicle.motorcycle": "motorcycle",
    "vehicle.bicycle": "bicycle",
    "movable_object.trafficcone": "traffic_cone",
    "movable_object.barrier": "barrier",
}


def detection_label(category: str) -> int | None:
    """Index into ``DETECTION_CLASSES`` of a nuScenes category, or None if it is not detected."""
    name = _CATEGORIES.get(category)
    return None if name is None else DETECTION_CLASSES.index(name)


def encode_boxes(boxes: Tensor) -> Tensor:
    """``[..., 9]`` boxes -> ``[..., 10]`` regression targets.

    ``x, y, z, log w, log l, log h, sin yaw, cos yaw, vx, vy``.
    """
    yaw = boxes[..., 6:7]
    return torch.cat(
        [boxes[..., :3], boxes[..., 3:6].log(), yaw.sin(), yaw.cos(), boxes[..., 7:]], dim=-1
    )


def decode_boxes(encoded: Tensor) -> Tensor:
    """Inverse of :func:`encode_boxes`; the yaw is in ``[-pi, pi]``."""
    yaw = torch.atan2(encoded[..., 6:7], encoded[..., 7:8])
    return torch.cat([encoded[..., :3], encoded[..., 3:6].exp(), yaw, encoded[..., 8:]], dim=-1)


def box_corners(boxes: Tensor) -> Tensor:
    """``[..., 8, 3]`` corners: the front face, then the back face in the same order."""
    signs = boxes.new_tensor(
        [[x, y, z] for x in (1, -1) for y, z in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    )
    width, length, height = boxes[..., 3:6].unbind(-1)
    x, y, z = (signs * torch.stack([length, width, height], dim=-1).unsqueeze(-2) / 2).unbind(-1)
    sin, cos = boxes[..., 6:7].sin(), boxes[..., 6:7].cos()
    rotated = torch.stack([x * cos - y * sin, x * sin + y * cos, z], dim=-1)
    return rotated + boxes[..., None, :3]
