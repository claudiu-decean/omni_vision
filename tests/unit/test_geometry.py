import math

import pytest
import torch
from PIL import Image
from torch import Tensor

from omni_vision.core.geometry import (
    ego_to_image,
    focal_length,
    invert_rigid,
    project,
    quaternion_matrix,
    rigid_transform,
)
from omni_vision.data.transforms import build_transform, eval_image_matrix

# Camera axes in the ego frame: camera z is ego x (forward), x is ego -y (right), y is ego -z.
FORWARD = [0.5, -0.5, 0.5, -0.5]
K = [[100.0, 0.0, 80.0], [0.0, 100.0, 45.0], [0.0, 0.0, 1.0]]


def _yaw(angle: float) -> list[float]:
    return [math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)]


def _ego2img(ref: Tensor, at_camera: Tensor, image: Tensor | None = None) -> Tensor:
    camera = rigid_transform(FORWARD, [1.0, 0.0, 1.5])
    image = torch.eye(4, dtype=torch.float64) if image is None else image
    return ego_to_image(
        intrinsics=K, ego_from_camera=camera, global_from_ego=at_camera,
        global_from_reference=ref, image=image,
    )  # fmt: skip


def test_quaternion_is_scalar_first_and_normalized() -> None:
    expected = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]).double()
    torch.testing.assert_close(quaternion_matrix(_yaw(math.pi / 2)), expected)
    torch.testing.assert_close(quaternion_matrix([2.0, 0.0, 0.0, 2.0]), expected)


def test_poses_keep_float64_precision() -> None:
    pose = rigid_transform([0.9, 0.1, -0.3, 0.2], [600.1, 1600.7, 1.3])
    assert pose[:3, 3].tolist() == [600.1, 1600.7, 1.3]
    # 1 - 2 (y^2 + z^2) and 2 (xy - wz) over the squared norm, 0.95
    expected = torch.tensor([1 - 0.26 / 0.95, 2 * (-0.03 - 0.18) / 0.95], dtype=torch.float64)
    torch.testing.assert_close(pose[0, :2], expected, atol=1e-12, rtol=0)


def test_invert_rigid_is_the_inverse() -> None:
    pose = rigid_transform([0.9, 0.1, -0.3, 0.2], [600.0, 1600.0, 1.0])
    identity = torch.eye(4, dtype=torch.float64)
    torch.testing.assert_close(invert_rigid(pose) @ pose, identity, atol=1e-12, rtol=0)


def test_projection_known_answer() -> None:
    pose = rigid_transform(_yaw(0.7), [600.0, 1600.0, 0.0])
    # 10 m in front of the camera, 2 m to its left and 1 m above it.
    points = torch.tensor([[11.0, 2.0, 2.5], [-9.0, 0.0, 1.5]])
    pixels, depth = project(points, _ego2img(pose, pose).float())
    torch.testing.assert_close(pixels[0], torch.tensor([60.0, 35.0]), atol=1e-3, rtol=0)
    torch.testing.assert_close(depth, torch.tensor([10.0, -10.0]), atol=1e-4, rtol=0)


def test_ego_to_image_applies_resize_and_crop_after_intrinsics() -> None:  # TC20
    pose = rigid_transform(_yaw(0.7), [600.0, 1600.0, 0.0])
    image = eval_image_matrix((90, 160), (32, 40))
    points = torch.tensor([[11.0, 2.0, 2.5]])
    full, _ = project(points, _ego2img(pose, pose).float())
    got, _ = project(points, _ego2img(pose, pose, image).float())
    expected = image[:2, :2].float() @ full[0] + image[:2, 2].float()
    torch.testing.assert_close(got[0], expected, atol=1e-3, rtol=0)


def test_projection_uses_camera_time_ego_pose() -> None:  # TC21
    ref = rigid_transform(_yaw(0.0), [600.0, 1600.0, 0.0])
    at_camera = rigid_transform(_yaw(0.0), [601.0, 1600.0, 0.0])  # the car drove 1 m forward
    pixels, depth = project(torch.tensor([[12.0, 2.0, 1.5]]), _ego2img(ref, at_camera).float())
    torch.testing.assert_close(depth, torch.tensor([10.0]), atol=1e-4, rtol=0)
    torch.testing.assert_close(pixels, torch.tensor([[60.0, 45.0]]), atol=1e-3, rtol=0)


# The last two leave odd crop margins (9 and 7 px), which torchvision rounds down and up.
@pytest.mark.parametrize("size", [(256, 448), (256, 704), (128, 128), (64, 129), (64, 126)])
@pytest.mark.parametrize("pixel", [(800, 450), (420, 300), (1100, 700)])
def test_projection_known_answer_after_resize_and_crop(  # TC20
    size: tuple[int, int], pixel: tuple[int, int]
) -> None:
    """Draws a dot in a full-size image and finds it again after the real image transform."""
    u, v = pixel
    img = Image.new("RGB", (1600, 900))
    img.paste((255, 255, 255), (u - 10, v - 10, u + 11, v + 11))  # centered on (u, v)
    out = build_transform(size, augment=False)(img)[0]
    ys, xs = torch.meshgrid(*(torch.arange(n).float() for n in size), indexing="ij")
    found = torch.stack([(xs * out).sum(), (ys * out).sum()]) / out.sum()
    matrix = eval_image_matrix((900, 1600), size)
    expected = matrix @ torch.tensor([u, v, 1.0, 1.0]).double()
    torch.testing.assert_close(found.double(), expected[:2], atol=0.1, rtol=0)


def test_geometry_stays_float32_under_autocast() -> None:  # TC48
    pose = rigid_transform(_yaw(0.7), [600.0, 1600.0, 0.0])
    points, matrix = torch.tensor([[51.2, 7.3, 0.4]]), _ego2img(pose, pose).float()
    expected = project(points, matrix)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got = project(points, matrix)
    for a, b in zip(got, expected, strict=True):
        assert a.dtype == torch.float32
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_project_keeps_points_on_the_camera_plane_finite() -> None:
    points = torch.tensor([[1.0, 2.0, 1.5]], requires_grad=True)
    identity = rigid_transform(_yaw(0.0), [0.0, 0.0, 0.0])
    pixels, depth = project(points, _ego2img(identity, identity).float())
    pixels.sum().backward()  # type: ignore[no-untyped-call]
    assert pixels.isfinite().all()
    assert abs(depth.item()) < 1e-4
    assert points.grad is not None
    assert points.grad.isfinite().all()


def test_project_broadcasts_over_cameras() -> None:
    pose = rigid_transform(_yaw(0.0), [0.0, 0.0, 0.0])
    matrices = _ego2img(pose, pose).float().expand(2, 6, 4, 4)
    pixels, depth = project(torch.rand(2, 1, 5, 3), matrices)
    assert pixels.shape == (2, 6, 5, 2)
    assert depth.shape == (2, 6, 5)


def test_focal_length_survives_rotation_and_resize() -> None:
    image = torch.diag(torch.tensor([0.5, 0.5, 1.0, 1.0], dtype=torch.float64))
    image[1, 2] = -40.0  # cropped at the top
    matrix = ego_to_image(
        intrinsics=[[1200.0, 0.0, 800.0], [0.0, 1190.0, 450.0], [0.0, 0.0, 1.0]],
        ego_from_camera=rigid_transform([0.5, -0.5, 0.4, -0.6], [1.0, 2.0, 1.5]),
        global_from_ego=rigid_transform([0.9, 0.0, 0.1, 0.3], [600.0, 1600.0, 0.0]),
        global_from_reference=rigid_transform([0.9, 0.0, 0.1, 0.3], [600.5, 1600.0, 0.0]),
        image=image,
    )
    focal = focal_length(matrix.float().expand(2, 3, 4, 4))
    torch.testing.assert_close(focal, torch.full((2, 3), 600.0), atol=1e-2, rtol=0)
