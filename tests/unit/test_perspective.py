"""Targets of the perspective head: the labeled boxes as each camera sees them."""

import math
from typing import Any

import pytest
import torch
from torch import Tensor

from omni_vision.models.detection.perspective import (
    BACKGROUND,
    CameraBoxes,
    assign_points,
    boxes_in_cameras,
)

SIZE = (100, 200)  # H, W


def _camera(
    azimuth: float = 0.0, at: tuple[float, float, float] = (0, 0, 0), zoom: float = 1.0
) -> Tensor:
    """A level camera at ``at``, turned left by ``azimuth``; focal length 100 at zoom 1."""
    sin, cos = math.sin(azimuth), math.cos(azimuth)
    forward, right, down = (cos, sin, 0.0), (sin, -cos, 0.0), (0.0, 0.0, -1.0)
    rotation = torch.tensor([right, down, forward])
    pose = torch.cat([rotation, -rotation @ torch.tensor(at, dtype=torch.float32)[:, None]], 1)
    k = torch.tensor([[100 * zoom, 0, 100 * zoom], [0, 100 * zoom, 50 * zoom], [0, 0, 1]])
    return torch.cat([k @ pose, torch.tensor([[0.0, 0, 0, 1]])])


def _box(x: float, y: float, z: float = 0.0, yaw: float = 0.0, v: Any = (0.0, 0.0)) -> Tensor:
    return torch.tensor([[x, y, z, 2.0, 4.0, 1.0, yaw, *v]])


def _seen(box: Tensor, *cameras: Tensor, size: tuple[int, int] = SIZE) -> list[CameraBoxes]:
    labels = torch.arange(len(box)) + 5
    return boxes_in_cameras(box, labels, torch.stack(cameras), size)


def _points(stride: int, level: int = 0) -> tuple[Tensor, Tensor, Tensor]:
    rows, cols = torch.meshgrid(
        torch.arange(SIZE[0] // stride), torch.arange(SIZE[1] // stride), indexing="ij"
    )
    points = (torch.stack([cols, rows], -1).flatten(0, 1) + 0.5) * stride - 0.5
    return points, torch.full((len(points),), stride), torch.full((len(points),), level)


def test_perspective_targets_known_box_and_focal_scaling() -> None:  # TC33
    # 10 m ahead and 10 m to the left would be at the edge; 5 m to the left is at u = 50.
    box = _box(10.0, 5.0, 1.0, yaw=0.3, v=(3.0, 4.0))
    (camera,) = _seen(box, _camera())
    assert camera.labels.tolist() == [5]
    assert camera.centers[0].tolist() == pytest.approx([50.0, 40.0], abs=1e-4)
    ray = math.atan2(5.0, 10.0)
    along = (3 * 10 + 4 * 5) / math.hypot(10, 5)
    left = (4 * 10 - 3 * 5) / math.hypot(10, 5)
    expected = [
        math.log(10.0 * 500 / 100),
        math.log(2.0),
        math.log(4.0),
        math.log(1.0),
        math.sin(0.3 - ray),
        math.cos(0.3 - ray),
        along,
        left,
    ]
    assert camera.boxes[0].tolist() == pytest.approx(expected, abs=1e-5)

    # Twice the focal length: at the same depth everything looks twice as large, as if it were
    # at half the depth.
    (zoomed,) = _seen(box, _camera(zoom=2.0), size=(200, 400))
    assert zoomed.centers[0].tolist() == pytest.approx([100.0, 80.0], abs=1e-4)
    assert float(zoomed.boxes[0, 0]) == pytest.approx(expected[0] - math.log(2), abs=1e-5)
    assert torch.allclose(zoomed.boxes[0, 1:], camera.boxes[0, 1:], atol=1e-5)
    assert float(zoomed.extents[0]) == pytest.approx(2 * float(camera.extents[0]), rel=1e-5)


def test_a_box_that_looks_the_same_has_the_same_target_in_every_camera() -> None:
    (front,) = _seen(_box(10.0, 2.0, yaw=0.3, v=(3.0, 1.0)), _camera())
    turn, at = 2.0, (1.5, -0.5, 1.6)
    sin, cos = math.sin(turn), math.cos(turn)
    x, y = at[0] + 10 * cos - 2 * sin, at[1] + 10 * sin + 2 * cos
    moved = _box(x, y, at[2], yaw=0.3 + turn, v=(3 * cos - sin, 3 * sin + cos))
    (side,) = _seen(moved, _camera(turn, at))
    for name in ("centers", "extents", "boxes"):
        assert torch.allclose(getattr(side, name), getattr(front, name), atol=1e-3), name


def test_each_camera_has_only_the_boxes_it_sees() -> None:
    ahead, behind, left, above = _box(10, 0), _box(-10, 0), _box(5, 20), _box(5, 0, 20)
    below, too_close = _box(5, 0, -20), _box(0.05, 0)
    boxes = torch.cat([ahead, behind, left, above, below, too_close])
    front, back = _seen(boxes, _camera(), _camera(math.pi))
    assert front.labels.tolist() == [5]
    assert back.labels.tolist() == [6]
    assert _seen(_box(0.3, 0), _camera())[0].labels.tolist() == [5]
    (none,) = _seen(torch.zeros(0, 9), _camera())
    assert none.labels.shape == (0,)
    assert none.boxes.shape == (0, 8)


def test_the_extent_reaches_to_the_farthest_side_of_the_2d_box() -> None:
    # The near face is 8 m away and 2 m wide and 1 m high: 12.5 px to each side.
    assert float(_seen(_box(10, 0), _camera())[0].extents[0]) == pytest.approx(12.5)
    # Only the part inside the image counts. The center is at u = 10. The left side would be at
    # u = -25, and the right side, whose far end is 12 m away, is at 100 - 800 / 12.
    (edge,) = _seen(_box(10, 9), _camera())
    assert float(edge.extents[0]) == pytest.approx(90 - 800 / 12, abs=1e-4)
    (edge,) = _seen(_box(10, -9), _camera())  # the same at the right edge
    assert float(edge.extents[0]) == pytest.approx(90 - 800 / 12, abs=1e-4)
    # The back of this box is behind the camera.
    assert float(_seen(_box(1, 0), _camera())[0].extents[0]) == 200.0


def test_points_near_the_center_learn_the_box() -> None:
    (camera,) = _seen(_box(10.0, 5.0, 1.0), _camera())  # at (50, 40), extent below 48
    points, strides, levels = _points(10)
    got = assign_points(camera, points, strides, levels, [48.0])
    hits = points[got.labels != BACKGROUND]
    # Cell centers closer than 15 px in both directions, also diagonally.
    near = {(x, y) for x in (44.5, 54.5, 64.5) for y in (34.5, 44.5, 54.5)}
    assert {tuple(p) for p in hits.tolist()} == near
    at = int(((points == torch.tensor([44.5, 34.5])).all(-1)).nonzero())
    assert int(got.labels[at]) == 5
    assert got.boxes[at, :2].tolist() == pytest.approx([0.55, 0.55], abs=1e-5)
    assert torch.equal(got.boxes[at, 2:], camera.boxes[0])
    assert float(got.centerness[at]) == pytest.approx(math.exp(-2.5 * 0.55), abs=1e-5)
    empty = got.labels == BACKGROUND
    assert not got.boxes[empty].any()
    assert not got.centerness[empty].any()


def test_a_visible_box_can_have_its_center_outside_the_image() -> None:
    (camera,) = _seen(torch.cat([_box(10, 10.5), _box(10, 15)]), _camera())
    assert camera.labels.tolist() == [5]  # at u = -5; no part of the other one is visible
    assert not len(_seen(_box(1, 1.5), _camera())[0].labels)  # beside the camera and behind it
    points, strides, levels = _points(10)
    got = assign_points(camera, points, strides, levels, [48.0])
    assert {float(x) for x in points[got.labels == 5][:, 0]} == {4.5}


def test_the_size_of_a_box_decides_its_level() -> None:
    boxes = torch.cat([_box(10, 0), _box(3.5, 0)])  # extents 12.5 and 66.7 px
    (camera,) = _seen(boxes, _camera())
    small, large = (_points(10, level) for level in (0, 1))
    points = [torch.cat(pair) for pair in zip(small, large, strict=True)]
    got = assign_points(camera, points[0], points[1], points[2], [48.0])
    assert set(got.labels[: len(small[0])].tolist()) == {BACKGROUND, 5}
    assert set(got.labels[len(small[0]) :].tolist()) == {BACKGROUND, 6}


def test_the_closer_center_wins() -> None:
    camera = CameraBoxes(
        labels=torch.tensor([1, 2]),
        centers=torch.tensor([[50.0, 50.0], [62.0, 50.0]]),
        extents=torch.tensor([5.0, 5.0]),
        boxes=torch.zeros(2, 8),
    )
    points = torch.tensor([[55.0, 50.0], [58.0, 50.0], [90.0, 50.0]])
    strides, levels = torch.full((3,), 10), torch.zeros(3, dtype=torch.long)
    got = assign_points(camera, points, strides, levels, [48.0])
    assert got.labels.tolist() == [1, 2, BACKGROUND]
    # An extent equal to the limit belongs to the next level.
    assert assign_points(camera, points, strides, levels, [5.0]).labels.tolist() == [BACKGROUND] * 3
    assert assign_points(camera, points, strides, levels + 1, [5.0]).labels[0] == 1


def test_an_image_without_boxes_is_background() -> None:
    (camera,) = _seen(torch.zeros(0, 9), _camera())
    points, strides, levels = _points(10)
    got = assign_points(camera, points, strides, levels, [48.0])
    assert set(got.labels.tolist()) == {BACKGROUND}
    assert got.boxes.shape == (len(points), 10)
    assert not got.boxes.any()
    assert not got.centerness.any()


def test_an_unknown_velocity_stays_unknown() -> None:
    (camera,) = _seen(_box(10, 0, v=(math.nan, math.nan)), _camera())
    got = assign_points(camera, *_points(10), [48.0])
    found = got.labels != BACKGROUND
    assert got.boxes[found, 8:].isnan().all()
    assert got.boxes[found, :8].isfinite().all()
    assert got.boxes[~found].isfinite().all()


@pytest.mark.mps
def test_the_targets_are_the_same_on_mps() -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("needs an Apple GPU")
    box, camera = _box(10.0, 5.0, 1.0, yaw=0.3, v=(3.0, 4.0)), _camera(0.1, (1.0, 0.2, 1.5))
    here = _seen(box, camera)[0]
    there = boxes_in_cameras(
        box.to("mps"), torch.tensor([5], device="mps"), camera[None].to("mps"), SIZE
    )[0]
    points, strides, levels = _points(10)
    a = assign_points(here, points, strides, levels, [48.0])
    b = assign_points(there, points.to("mps"), strides.to("mps"), levels.to("mps"), [48.0])
    assert torch.equal(a.labels, b.labels.cpu())
    assert torch.allclose(a.boxes, b.boxes.cpu(), atol=1e-4)
