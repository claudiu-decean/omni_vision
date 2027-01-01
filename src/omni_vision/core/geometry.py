"""Rigid transforms and camera projection (docs/specs/36-bevformer-pipeline/design.md, D1).

``a_from_b`` maps homogeneous column vectors in frame ``b`` to frame ``a``. Global coordinates are
about 1 km from the origin, so poses are float64 and stay on the CPU. Only their product, which is
relative to the car, goes to the GPU as float32.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor

MIN_DEPTH = 1e-5
CAMERA_HEIGHT = 1.5  # of camera_ring, in meters


def quaternion_matrix(q: Sequence[float]) -> Tensor:
    """Rotation matrix ``[3, 3]`` of a scalar-first quaternion, which is normalized first."""
    exact = torch.tensor(q, dtype=torch.float64)
    w, x, y, z = (exact / exact.norm()).tolist()
    return torch.tensor(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=torch.float64,
    )


def rigid_transform(rotation: Sequence[float], translation: Sequence[float]) -> Tensor:
    """``[4, 4]`` float64 transform from a scalar-first quaternion and a translation."""
    out = torch.eye(4, dtype=torch.float64)
    out[:3, :3] = quaternion_matrix(rotation)
    out[:3, 3] = torch.tensor(translation, dtype=torch.float64)
    return out


def invert_rigid(transform: Tensor) -> Tensor:
    out = torch.eye(4, dtype=transform.dtype)
    rotation = transform[:3, :3].T
    out[:3, :3] = rotation
    out[:3, 3] = -rotation @ transform[:3, 3]
    return out


def ego_to_image(
    *,
    intrinsics: Sequence[Sequence[float]],
    ego_from_camera: Tensor,
    global_from_ego: Tensor,
    global_from_reference: Tensor,
    image: Tensor,
) -> Tensor:
    """``[4, 4]`` float64 matrix from the ego frame at the reference time to network-input pixels.

    ``global_from_ego`` is the ego pose when this camera fired, which differs from the reference
    time. ``image`` maps full-size pixels to network-input pixels.
    """
    k = torch.eye(4, dtype=torch.float64)
    k[:3, :3] = torch.tensor(intrinsics, dtype=torch.float64)
    ego_from_reference = invert_rigid(global_from_ego) @ global_from_reference
    return image @ k @ invert_rigid(ego_from_camera) @ ego_from_reference


def focal_length(ego2img: Tensor) -> Tensor:
    """Horizontal focal length in pixels ``[...]`` of ``[..., 4, 4]`` projection matrices.

    The first row is ``fx * right + cx * forward`` and the third is ``forward``, both unit vectors.
    """
    right, forward = ego2img[..., 0, :3], ego2img[..., 2, :3]
    across = right - (right * forward).sum(-1, keepdim=True) * forward
    focal: Tensor = torch.linalg.vector_norm(across, dim=-1)
    return focal


def project(points: Tensor, ego2img: Tensor) -> tuple[Tensor, Tensor]:
    """Project ``[..., P, 3]`` points with ``[..., 4, 4]`` matrices.

    Returns pixels ``[..., P, 2]`` and depth ``[..., P]``. Pixels are finite but have no meaning
    where depth is not positive, so callers must mask those points. Always runs in float32.
    """
    with torch.autocast(points.device.type, enabled=False):
        points, ego2img = points.float(), ego2img.float()
        rotation, translation = ego2img[..., :3, :3], ego2img[..., :3, 3]
        camera = points @ rotation.transpose(-1, -2) + translation.unsqueeze(-2)
        depth = camera[..., 2]
        return camera[..., :2] / depth.clamp(min=MIN_DEPTH).unsqueeze(-1), depth


def camera_ring(count: int, image_size: tuple[int, int]) -> Tensor:
    """``ego2img`` ``[N, 4, 4]`` of ``count`` cameras around the car, looking outwards."""
    h, w = image_size
    # Each camera covers a little more than its share of the circle.
    focal = w / 2 / math.tan(min(math.pi / count * 1.1, math.radians(75)))
    k = [[focal, 0.0, (w - 1) / 2], [0.0, focal, (h - 1) / 2], [0.0, 0.0, 1.0]]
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
