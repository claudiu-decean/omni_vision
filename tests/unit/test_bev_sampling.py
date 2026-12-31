from typing import Any

import pytest
import torch
from torch import Tensor

from omni_vision.components import build
from omni_vision.core.errors import ConfigError
from omni_vision.core.geometry import focal_length, project
from omni_vision.core.types import ViewGeometry
from omni_vision.models.bev.sampling import cell_centers, is_seen, sample_level

RANGE = (-20.0, -12.0, -2.0, 20.0, 12.0, 4.0)


def _ego2img(size: tuple[int, int]) -> Tensor:
    cfg = {"name": "synthetic_multiview", "cameras": 3, "image_size": size}
    matrices: Tensor = build("dataset", cfg).ego2img
    return matrices


def test_cells_follow_ego_x_along_columns_and_ego_y_along_rows() -> None:
    points = cell_centers((6, 10), RANGE, heights=3)
    assert points.shape == (6, 10, 3, 3)
    assert points[0, 0, 0].tolist() == [-18, -10, -1]
    assert points[0, 1, 0].tolist() == [-14, -10, -1]
    assert points[1, 0, 0].tolist() == [-18, -6, -1]
    assert points[5, 9, 2].tolist() == [18, 10, 3]


@pytest.mark.parametrize("stride", [8, 16, 32, 64])
def test_a_level_is_sampled_at_the_right_pixel(stride: int) -> None:
    """Each map cell holds the pixel at its center, so sampling returns the pixel asked for."""
    h, w = 448, 800  # 800 is not a multiple of 64
    rows, columns = -(-h // stride), -(-w // stride)
    v = (torch.arange(rows) + 0.5) * stride - 0.5
    u = (torch.arange(columns) + 0.5) * stride - 0.5
    level = torch.stack(torch.meshgrid(u, v, indexing="xy")).expand(6, 2, rows, columns)
    # Away from the outer half cell, where the map is blended with zeros.
    low, high = torch.tensor([32.0, 32.0]), torch.tensor([w - 33.0, h - 33.0])
    pixels = low + (high - low) * torch.rand(
        2, 3, 50, 2, generator=torch.Generator().manual_seed(0)
    )
    out = sample_level(level, stride, pixels, torch.ones(2, 3, 50, dtype=torch.bool))
    torch.testing.assert_close(out, pixels.transpose(2, 3), atol=1e-2, rtol=0)


def test_points_behind_or_beside_the_camera_are_not_seen() -> None:
    size = (64, 128)
    ahead = [[10.0, 0.0, 1.5], [-10.0, 0.0, 1.5], [10.0, 0.0, 30.0], [1.0, 9.0, 1.5]]
    pixels, depth = project(torch.tensor(ahead), _ego2img(size)[0])
    seen = is_seen(pixels, depth, size)
    assert seen.tolist() == [True, False, False, False]
    edges = torch.tensor([[-0.5, 0.0], [-0.6, 0.0], [127.4, 63.4], [127.5, 0.0], [0.0, 63.5]])
    assert is_seen(edges, torch.ones(5), size).tolist() == [True, False, True, False, False]
    assert not is_seen(torch.zeros(2, 2), torch.tensor([0.0, -1.0]), size).any()
    out = sample_level(torch.ones(1, 2, 8, 16), 8, pixels[None, None], seen[None, None])
    torch.testing.assert_close(out[0, 0, :, 0], torch.ones(2))
    assert not out[0, 0, :, 1:].any()


def test_half_precision_maps_are_sampled_at_full_precision() -> None:
    pixels = torch.tensor([[[[700.3, 100.7]]]])
    level = torch.rand(1, 4, 56, 100, dtype=torch.float16)
    seen = torch.ones(1, 1, 1, dtype=torch.bool)
    out = sample_level(level, 8, pixels, seen)
    torch.testing.assert_close(out, sample_level(level.float(), 8, pixels, seen))


def _ipm(**kw: Any) -> Any:
    cfg = {"name": "ipm", "out_channels": 4, "bev_size": [24, 40], "pc_range": list(RANGE)}
    return build(
        "bev_encoder", {**cfg, "num_heights": 3, **kw}, in_channels=2, level_strides=(8, 16)
    )


def test_the_points_of_ipm_are_not_saved_with_the_weights() -> None:
    assert set(_ipm().state_dict()) == {n for n, _ in _ipm().named_parameters()}


def _views(size: tuple[int, int]) -> ViewGeometry:
    ego2img = _ego2img(size)[None]
    return ViewGeometry(ego2img, focal_length(ego2img), size)


def test_ipm_averages_the_cameras_that_see_a_point() -> None:
    size = (64, 128)
    levels = [torch.ones(3, 2, 8, 16), torch.ones(3, 2, 4, 8)]
    lifted = _ipm().lift(levels, _views(size))
    assert lifted.shape == (1, 3 * 2, 24, 40)
    points = cell_centers((24, 40), RANGE, 3).flatten(0, 2)
    pixels, depth = project(points, _ego2img(size))
    # Away from the image border, a point has the value of the maps, 1 on both levels.
    inner = is_seen(pixels - 8, depth, (48, 112))
    count = inner.sum(0).view(24, 40, 3)
    seen = is_seen(pixels, depth, size).sum(0).view(24, 40, 3)
    values = lifted[0].unflatten(0, (3, 2)).permute(2, 3, 0, 1)
    torch.testing.assert_close(values[(count > 0) & (count == seen)].unique(), torch.ones(1))
    assert not values[seen == 0].any()
    assert (seen == 0).any()
    assert ((count > 1) & (count == seen)).any()


def test_ipm_puts_a_feature_on_its_viewing_ray() -> None:
    size = (64, 128)
    points = cell_centers((24, 40), RANGE, 3)
    target = points[14, 32, 1]  # x = 12.5, y = 2.5, z = 1: ahead, a little to the left
    pixels, _ = project(target[None], _ego2img(size)[0])
    u, v = ((pixels[0] + 0.5) / 8).long().tolist()
    levels = [torch.zeros(3, 2, 8, 16), torch.zeros(3, 2, 4, 8)]
    levels[0][0, 0, v, u] = 1
    lifted = _ipm().lift(levels, _views(size))[0].unflatten(0, (3, 2))
    assert lifted[1, 0, 14, 32] > 0
    assert not lifted[:, 1].any()  # the other channel
    # Exactly the points within one map cell of the feature, in the camera that has it.
    where, depth = project(points.flatten(0, 2), _ego2img(size)[0])
    center = torch.tensor([u, v]) * 8 + 3.5
    near = is_seen(where, depth, size) & ((where - center).abs() < 8 - 1e-3).all(-1)
    lit = (lifted[:, 0] > 0).permute(1, 2, 0).flatten()
    assert 0 < near.sum() < len(near) / 5
    assert lit[near].all()
    far = ((where - center).abs() > 8 + 1e-3).any(-1)
    assert not lit[far | (depth < 0)].any()


def test_seen_points_at_the_image_border_keep_their_full_value() -> None:
    pixels = torch.tensor([[[[-0.5, -0.5], [799.4, 447.4], [0.0, 200.0]]]])
    for stride in (8, 16, 32, 64):
        level = torch.ones(1, 1, -(-448 // stride), -(-800 // stride))
        out = sample_level(level, stride, pixels, torch.ones(1, 1, 3, dtype=torch.bool))
        torch.testing.assert_close(out, torch.ones(1, 1, 1, 3))


@pytest.mark.parametrize("heights", [0, 2.5, "4"])
def test_ipm_rejects_an_impossible_number_of_heights(heights: Any) -> None:
    with pytest.raises(ConfigError, match=r"model\.bev_encoder\.num_heights"):
        _ipm(num_heights=heights)
