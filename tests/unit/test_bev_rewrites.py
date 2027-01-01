"""The forms that ONNX and CoreML can convert give the results of the code before them (ADR-0007).

The functions named ``earlier_*`` are copies of that code. Outputs are compared bit for bit, the
attention gradients within rounding.
"""

from collections.abc import Sequence
from typing import Any

import pytest
import torch
import torch.nn.functional as nnf
from torch import Tensor

from omni_vision.components import build
from omni_vision.core.geometry import focal_length, project, rigid_transform
from omni_vision.core.types import ViewGeometry
from omni_vision.models.bev.bevformer import SeenQueries
from omni_vision.models.bev.deformable import DeformableAttention
from omni_vision.models.bev.sampling import OUTSIDE, cell_centers, is_seen, sample_level
from omni_vision.models.bev.temporal import warp_bev

RANGE = (-20.0, -12.0, -2.0, 20.0, 12.0, 4.0)
SIZE = (64, 128)
STRIDES = (8, 16)


def _views(rig: str) -> ViewGeometry:
    """Two samples with three cameras each; the cars are turned differently."""
    ego2img = build("dataset", {"name": "synthetic_multiview", "image_size": SIZE}).ego2img
    turn = torch.stack([torch.eye(4), rigid_transform([0.9, 0, 0, 0.436], [1, 2, 0]).float()])
    ego2img = ego2img @ turn[:, None]
    if rig == "one camera sees nothing":
        ego2img[0, 1, 2, 3] = -1000
    if rig == "no camera sees anything":
        ego2img[..., 2, 3] = -1000
    return ViewGeometry(ego2img, focal_length(ego2img), SIZE)


RIGS = ["all cameras see cells", "one camera sees nothing", "no camera sees anything"]


def earlier_find(points: Tensor, views: ViewGeometry) -> list[Tensor]:
    heights = points.shape[2]
    pixels, depth = project(points.flatten(0, 2), views.ego2img)
    seen = is_seen(pixels, depth, views.image_size)
    b, n = seen.shape[:2]
    pixels, seen = pixels.view(b * n, -1, heights, 2), seen.view(b * n, -1, heights)
    hit = seen.any(-1)
    length = max(1, int(hit.sum(1).max()))
    index = hit.int().argsort(dim=1, descending=True, stable=True)[:, :length]
    rows = torch.arange(b * n, device=index.device)[:, None]
    return [index, pixels[rows, index], seen[rows, index]]


def _check_lookup(rig: str, device: str) -> None:
    views = _views(rig)
    views = ViewGeometry(views.ego2img.to(device), views.focal.to(device), SIZE)
    points = cell_centers((24, 40), RANGE, 4).to(device)
    found = SeenQueries.find(points, views)
    for new, old in zip(
        [found.index, found.pixels, found.seen], earlier_find(points, views), strict=True
    ):
        assert new.dtype == old.dtype
        assert torch.equal(new, old)


@pytest.mark.parametrize("rig", RIGS)
def test_lookup_equals_the_stable_sort(rig: str) -> None:  # TC1
    _check_lookup(rig, "cpu")


@pytest.mark.mps
@pytest.mark.parametrize("rig", RIGS)
def test_lookup_equals_the_stable_sort_on_mps(rig: str) -> None:  # TC2
    _check_lookup(rig, "mps")


def earlier_attention(
    self: Any,
    query: Tensor,
    reference: Tensor,
    maps: Sequence[Tensor],
    strides: Sequence[int],
    seen: Tensor | None,
) -> Tensor:
    b, q, dims = query.shape
    heads, _, refs, points = self.shape
    offsets = self.offsets(query).view(b, q, *self.shape, 2)
    weights = self.weights(query).view(b, q, heads, -1).softmax(-1).view(b, q, *self.shape)
    reference = reference.float()
    if seen is not None:
        weights = weights * seen[:, :, None, None, :, None]
        reference = torch.where(seen.unsqueeze(-1), reference, 0.0)
    weights = weights.permute(0, 2, 1, 3, 4, 5)
    out = query.new_zeros(())
    for i, (level, stride) in enumerate(zip(maps, strides, strict=True)):
        h, w = level.shape[-2:]
        value = self.value(level).reshape(b * heads, dims // heads, h, w)
        cells = (reference + 0.5) / stride
        where = cells[:, :, None, :, None] + offsets[:, :, :, i].float()
        grid = where / torch.tensor([w, h], device=where.device) * 2 - 1
        grid = grid.transpose(1, 2).reshape(b * heads, q, refs * points, 2)
        sampled = nnf.grid_sample(value.float(), grid, align_corners=False).to(value.dtype)
        weight = weights[:, :, :, i].reshape(b * heads, 1, q, refs * points)
        out = out + (sampled * weight).sum(-1)
    result: Tensor = self.output(out.view(b, dims, q).transpose(1, 2).to(query.dtype))
    return result


@pytest.mark.parametrize("half", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_attention_equals_the_earlier_code(half: bool, masked: bool) -> None:  # TC17
    torch.manual_seed(0)
    attention = DeformableAttention(8, num_levels=2, num_references=3, num_heads=2, num_points=4)
    torch.nn.init.normal_(attention.offsets.weight)
    torch.nn.init.normal_(attention.weights.weight)
    query, reference = torch.randn(2, 50, 8), torch.rand(2, 50, 3, 2) * torch.tensor([128, 64])
    maps = [torch.rand(2, 8, SIZE[0] // s, SIZE[1] // s) for s in STRIDES]
    seen = torch.rand(2, 50, 3) > 0.3 if masked else None
    results = []
    for forward in (DeformableAttention.forward, earlier_attention):
        attention.zero_grad()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=half):
            out = forward(attention, query, reference, maps, STRIDES, seen)
        out.float().square().sum().backward()  # type: ignore[no-untyped-call]
        results.append([out, *(p.grad for p in attention.parameters())])
    new, old = results
    assert new[0] is not None
    assert old[0] is not None
    assert torch.equal(new[0], old[0])
    for a, b in zip(new[1:], old[1:], strict=True):
        torch.testing.assert_close(a, b)  # the order of summing gradients may differ


def earlier_sample_level(level: Tensor, stride: int, pixels: Tensor, seen: Tensor) -> Tensor:
    b, n = pixels.shape[:2]
    h, w = level.shape[-2:]
    covered = stride * torch.tensor([w, h])
    grid = (pixels.float() + 0.5) / covered * 2 - 1
    edge = 1 - 1 / torch.tensor([w, h])
    grid = torch.where(seen.unsqueeze(-1), grid.clamp(-edge, edge), OUTSIDE)
    out = nnf.grid_sample(level.float(), grid.flatten(0, 1).unsqueeze(2), align_corners=False)
    return out.reshape(b, n, *out.shape[1:3])


@pytest.mark.parametrize("rig", RIGS)
def test_ipm_equals_the_earlier_code(rig: str) -> None:  # TC17
    torch.manual_seed(0)
    views = _views(rig)
    cfg = {"name": "ipm", "out_channels": 4, "bev_size": [24, 40], "pc_range": list(RANGE)}
    encoder = build("bev_encoder", cfg, in_channels=2, level_strides=STRIDES)
    levels = [torch.rand(6, 2, SIZE[0] // s, SIZE[1] // s) for s in STRIDES]

    pixels, depth = project(encoder.points.flatten(0, 2), views.ego2img)
    seen = is_seen(pixels, depth, SIZE)
    total = depth.new_zeros(())
    for level, stride in zip(levels, STRIDES, strict=True):
        sampled = earlier_sample_level(level, stride, pixels, seen)
        assert torch.equal(sample_level(level, stride, pixels, seen), sampled)
        total = total + sampled.sum(1)
    mean = total / (len(levels) * seen.sum(1).clamp(min=1).unsqueeze(1))
    expected = mean.reshape(2, 2, 24, 40, -1).movedim(-1, 1).flatten(1, 2)
    assert torch.equal(encoder.lift(levels, views), expected)


def test_warp_equals_the_earlier_code() -> None:  # TC17
    torch.manual_seed(0)
    history = torch.rand(2, 3, 24, 40)
    motion = torch.stack([torch.eye(4), rigid_transform([0.9, 0, 0, 0.436], [3, -2, 0]).float()])

    cells = cell_centers((24, 40), RANGE, 1)[:, :, 0, :2]
    then = cells.flatten(0, 1) @ motion[:, :2, :2].transpose(1, 2) + motion[:, None, :2, 3]
    low, high = torch.tensor(RANGE[:2]), torch.tensor(RANGE[3:5])
    grid = (then - low) / (high - low) * 2 - 1
    covered = (grid.abs() <= 1).all(-1).view(-1, 1, 24, 40)
    edge = 1 - 1 / torch.tensor([40.0, 24.0])
    grid = grid.clamp(-edge, edge).view(-1, 24, 40, 2)
    warped, usable = warp_bev(history, motion, RANGE)
    assert torch.equal(warped, nnf.grid_sample(history, grid, align_corners=False))
    assert torch.equal(usable, covered)
    assert not covered.all()
