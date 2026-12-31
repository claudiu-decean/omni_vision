import math
from typing import Any

import pytest
import torch
from PIL import Image

from omni_vision.components import build
from omni_vision.core.errors import ConfigError
from omni_vision.core.geometry import focal_length, project
from omni_vision.data.datamodule import collate
from omni_vision.data.synthetic_multiview import _inside
from omni_vision.utils.draw import COLORS, box_segments, camera_grid, draw_boxes, draw_sample

BLACK = torch.zeros(3, 64, 128)


def _ds(split: str = "train", **kw: Any) -> Any:
    return build("dataset", {"name": "synthetic_multiview", **kw}, split=split, seed=0)


def test_samples_have_the_multiview_format_and_repeat() -> None:
    ds = _ds()
    batch = collate([ds[1], ds[2]])
    assert batch["image"].shape == (2, 2, 3, 3, 64, 128)
    assert batch["ego2img"].shape == (2, 2, 3, 4, 4)
    assert batch["ego_motion"].shape == (2, 1, 4, 4)
    assert len(batch["boxes_3d"]) == 2
    torch.testing.assert_close(ds[1]["image"], batch["image"][0])
    assert not torch.equal(ds[1]["image"], _ds("val")[1]["image"])


def test_building_and_reading_leaves_the_global_random_state_alone() -> None:
    before = torch.get_rng_state()
    _ds()[0]
    assert torch.equal(torch.get_rng_state(), before)


def test_every_box_is_seen_at_its_projected_position() -> None:
    ds = _ds(max_boxes=1, history=[])
    for sample in (ds[i] for i in range(16)):
        pixels, depth = project(sample["boxes_3d"][:, :3], sample["ego2img"][0])
        size = torch.tensor([128, 64])
        seen = (depth[:, 0] > 0) & ((pixels[:, 0] >= 0) & (pixels[:, 0] < size - 1)).all(-1)
        assert seen.any()
        color = ds.colors[sample["labels_3d"][0]]
        for view in seen.nonzero().flatten():
            u, v = pixels[view, 0].round().long()
            patch = sample["image"][0, view, :, v, u]
            torch.testing.assert_close(patch / patch.norm(), color / color.norm())


def _corners(x: float, y: float, z: float, w: float, l: float, h: float, yaw: float) -> Any:  # noqa: E741
    """The eight corners, written out here so the test does not depend on ``box_corners``."""
    c, s = math.cos(yaw), math.sin(yaw)
    offsets = [(i * l / 2, j * w / 2, k * h / 2) for i in (1, -1) for j in (1, -1) for k in (1, -1)]
    return torch.tensor([[x + c * a - s * b, y + s * a + c * b, z + d] for a, b, d in offsets])


@pytest.mark.parametrize("frame", [0, 1])
def test_patches_cover_the_box_in_the_current_and_the_history_frame(frame: int) -> None:
    ds = _ds(max_boxes=1, image_size=(256, 512), num_train=40)
    compared = 0
    for i in (i for i in range(40) if i % 4):  # with history
        sample = ds[i]
        x, y, z, w, length, h, yaw, vx, vy = sample["boxes_3d"][0].tolist()
        if frame == 0:  # half a second ago, when the car was 2 m further back
            x, y = x - 0.5 * vx + 2.0, y - 0.5 * vy
        for view, matrix in enumerate(ds.ego2img):
            pixels, depth = project(_corners(x, y, z, w, length, h, yaw), matrix)
            low, high = pixels.amin(0), pixels.amax(0)
            if depth.min() < 0.5 or low.min() < 0 or (high > torch.tensor([511, 255])).any():
                continue
            v, u = (sample["image"][frame, view].amax(0) > 0.2).nonzero().unbind(1)
            found = torch.stack([u.min(), v.min(), u.max(), v.max()]).float()
            torch.testing.assert_close(found, torch.cat([low, high]), atol=1, rtol=0)
            compared += 1
    assert compared > 10


def _render(ds: Any, *boxes: list[float]) -> Any:
    labels = torch.arange(len(boxes))
    return ds._render(torch.tensor(boxes), labels, torch.Generator().manual_seed(0))


def _box(x: float, y: float = 0.0, yaw: float = 0.0, size: float = 2.0) -> list[float]:
    return [x, y, 1.5, size, size, size, yaw, 0.0, 0.0]


def test_near_boxes_cover_far_ones_and_hidden_boxes_are_reported() -> None:
    ds = _ds()
    for order in ([_box(8), _box(16)], [_box(16), _box(8)]):
        images, visible = _render(ds, *order)
        near = 0 if order[0][0] == 8 else 1
        assert visible == [near]
        center = images[0, :, 32, 64]
        torch.testing.assert_close(center / center.norm(), ds.colors[near] / ds.colors[near].norm())


def test_the_front_half_is_brighter() -> None:
    ds = _ds()
    left_of_center, right_of_center = 60, 67  # +y is left in the image
    for yaw, bright in ((math.pi / 2, left_of_center), (-math.pi / 2, right_of_center)):
        row = _render(ds, _box(10, yaw=yaw))[0][0, :, 32].amax(0)
        dim = left_of_center + right_of_center - bright
        assert row[bright] == 2 * row[dim]
    facing, away = (_render(ds, _box(10, yaw=yaw))[0][0, :, 32, 64].amax() for yaw in (math.pi, 0))
    assert facing == 2 * away


def test_only_visible_boxes_are_labeled_and_a_box_beside_the_camera_is_drawn() -> None:
    ds = _ds(num_train=64)
    for i in range(64):
        sample = ds[i]
        _, visible = ds._render(sample["boxes_3d"], sample["labels_3d"], torch.Generator())
        assert visible == list(range(len(sample["boxes_3d"])))
        assert visible
    images, visible = _render(ds, [1.0, 1.5, 1.0, 2.0, 8.0, 1.5, 0.0, 0.0, 0.0])
    assert visible == [0]
    assert images[0, 0, :, :32].max() > 0.2  # it reaches behind camera 0, which sees its front


def test_poses_agree_with_the_ego_motion() -> None:
    now, then = (torch.tensor(_ds()[i]["meta"]["global_from_ego"]) for i in (2, 1))
    motion = torch.linalg.inv(then) @ now
    torch.testing.assert_close(motion.float(), _ds()[2]["ego_motion"][0])


def test_scene_start_has_no_history() -> None:
    ds = _ds()
    assert [ds[i]["history_valid"].tolist() for i in (0, 1, 4)] == [[False], [True], [False]]
    torch.testing.assert_close(ds[4]["ego_motion"][0], torch.eye(4))


@pytest.mark.parametrize("bad", [{"cameras": 2}, {"history": [0]}, {"num_classes": 11}])
def test_bad_settings_are_rejected(bad: dict[str, Any]) -> None:
    with pytest.raises(ConfigError, match=f"data.{next(iter(bad))}"):
        _ds(**bad)


def _pixels(image: Image.Image) -> torch.Tensor:
    pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    return pixels.view(image.height, image.width, 3)


def _drawn(image: Image.Image, label: int) -> torch.Tensor:
    return (_pixels(image) == torch.tensor(COLORS[label])).all(-1)


def test_draw_boxes_outlines_the_box_in_front_of_the_camera() -> None:
    ego2img = _ds().ego2img[0]
    box = torch.tensor([[10.0, 0.0, 1.5, 2.0, 4.0, 1.5, 0.0, 0.0, 0.0]])
    drawn = _drawn(draw_boxes(BLACK, ego2img, box, torch.tensor([5])), 5)
    rows, columns = drawn.any(1).nonzero().flatten(), drawn.any(0).nonzero().flatten()
    near, _ = project(torch.tensor([[8.0, 1.0, 2.25], [8.0, -1.0, 0.75]]), ego2img)
    found = torch.stack([columns[[0, -1]], rows[[0, -1]]], dim=1).float()
    torch.testing.assert_close(found, near, atol=2, rtol=0)
    behind = box * torch.tensor([-1.0, *[1.0] * 8])
    assert not _drawn(draw_boxes(BLACK, ego2img, behind, torch.tensor([5])), 5).any()


def test_edges_are_cut_half_a_meter_in_front_of_the_camera() -> None:
    ego2img = _ds().ego2img[0]  # looks along x, so the depth is x
    for yaw, crosses in ((0.0, 2), (math.pi, 0)):  # the front is ahead, or behind the camera
        box = torch.tensor([1.0, 1.5, 1.0, 2.0, 8.0, 1.5, yaw, 0.0, 0.0])  # from x = -3 to 5
        lines = box_segments(box, ego2img)
        assert len(lines) == 4 + 4 + crosses  # the face ahead, the four cut edges, the cross
        ends = torch.tensor(lines).view(-1, 2)
        for x, count in ((5.0, 3 + crosses / 2), (0.5, 1)):
            for y, z in ((0.5, 0.25), (0.5, 1.75), (2.5, 0.25), (2.5, 1.75)):
                pixel, _ = project(torch.tensor([[x, y, z]]), ego2img)
                assert ((ends - pixel).abs().amax(1) < 0.01).sum() == count


def test_draw_sample_moves_boxes_into_the_history_frame() -> None:
    sample = _ds(cameras=4)[1]
    grid = draw_sample(sample, 0)
    assert grid.size == (3 * 128, 2 * 64)
    unmoved = {**sample, "ego_motion": torch.eye(4)[None]}
    assert grid.tobytes() != draw_sample(unmoved, 0).tobytes()
    assert draw_sample(sample).tobytes() == draw_sample(unmoved).tobytes()  # the current frame


def test_draw_sample_turns_boxes_into_the_history_frame() -> None:
    ego2img = _ds(cameras=4).ego2img
    motion = torch.eye(4)
    motion[:2] = torch.tensor([[0.0, -1.0, 0.0, 4.0], [1.0, 0.0, 0.0, -1.0]])  # 90 degrees left
    then, now = torch.full((4, 3, 64, 128), 0.2), torch.zeros(4, 3, 64, 128)
    sample = {
        "image": torch.stack([then, now]),
        "ego2img": ego2img.expand(2, -1, -1, -1),
        "ego_motion": motion[None],
        "boxes_3d": torch.tensor([[2.0, -6.0, 1.0, 2.0, 4.0, 1.5, 0.0, 0.0, 0.0]]),
        "labels_3d": torch.tensor([5]),
    }
    # x' = -y + 4 = 10, y' = x - 1 = 1, heading left
    box = torch.tensor([[10.0, 1.0, 1.0, 2.0, 4.0, 1.5, math.pi / 2, 0.0, 0.0]])
    expected = camera_grid([draw_boxes(then[0], m, box, sample["labels_3d"]) for m in ego2img])
    found = draw_sample(sample, 0)
    different = _pixels(found) != _pixels(expected)
    assert different.any(-1).sum() <= 4  # rounding of line ends


def _render_one(ds: Any, box: list[float]) -> Any:
    label = torch.zeros(1, dtype=torch.long)
    return ds._render(torch.tensor([box]), label, torch.Generator().manual_seed(0))


def test_a_box_across_the_border_is_as_tall_as_its_visible_part() -> None:
    ds = _ds(image_size=(256, 512))
    # A long wall that comes closer until it leaves camera 0 on the left.
    wall = [10.0, 6.0, 1.5, 0.2, 18.0, 2.0, 0.0, 0.0, 0.0]
    image = _render_one(ds, wall)[0][0]
    column = (image[:, :, 0].amax(0) > 0.2).nonzero().flatten()
    _, depth = project(torch.tensor([[1.0, 6.0, 1.5]]), ds.ego2img[0])
    focal = float(focal_length(ds.ego2img[0]))
    # The left border of the image sees the wall at y = 6, half an image left of the center.
    x = 6.0 * focal / 255.5
    expected = 2.0 * focal / x
    assert depth[0] < x  # the hidden end is nearer and would be taller
    assert abs(len(column) - expected) < 0.06 * expected + 2


def test_lines_are_cut_at_the_left_and_right_border() -> None:
    lines = [
        [-10.5, 0.0, 9.5, 20.0],  # crosses the left border half way
        [109.5, 40.0, 89.5, 60.0],  # and the right one, drawn from outside
        [50.0, -30.0, 50.0, 200.0],  # vertical, and never cut at the top
        [-20.0, 0.0, -5.0, 900.0],  # outside
        [120.0, 0.0, 101.0, 900.0],
    ]
    ends = _inside(torch.tensor(lines), width=100)
    expected = [[-0.5, 10], [99.5, 50], [50, -30], [9.5, 20], [89.5, 60], [50, 200]]
    torch.testing.assert_close(ends, torch.tensor(expected))


def test_labels_belong_to_the_boxes_that_are_kept() -> None:
    ds = _ds(num_train=64, max_boxes=6)
    dropped = 0
    for i in range(64):
        g = torch.Generator().manual_seed(ds.seed * 1_000_003 + i)
        boxes, labels = ds._boxes(g)
        sample = ds[i]
        kept = [int((boxes == b).all(1).nonzero()) for b in sample["boxes_3d"]]
        assert sample["labels_3d"].tolist() == labels[kept].tolist()
        dropped += len(boxes) - len(kept)
    assert dropped > 0
