import math
from collections.abc import Sequence
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from omni_vision.core.errors import ConfigError
from omni_vision.models.bev.deformable import DeformableAttention

STRIDES = (8, 32)


def _maps(b: int, c: int, h: int = 64, w: int = 96) -> list[Tensor]:
    return [torch.rand(b, c, h // s, w // s) for s in STRIDES]


def _ramp(stride: int, h: int = 64, w: int = 96) -> Tensor:
    """Two channels that hold the pixel ``(u, v)`` at the center of each cell."""
    u, v = ((torch.arange(n // stride) + 0.5) * stride - 0.5 for n in (w, h))
    return torch.stack(torch.meshgrid(u, v, indexing="xy"))[None]


def _transparent(dims: int = 2, **kw: Any) -> DeformableAttention:
    """Returns what it samples: no offsets, equal weights, identity projections."""
    attention = DeformableAttention(dims, **{"num_heads": 1, "num_points": 1, **kw})
    for layer in (attention.offsets, attention.weights, attention.value, attention.output):
        for parameter in layer.parameters():
            nn.init.zeros_(parameter)
    nn.init.dirac_(attention.value.weight)
    nn.init.eye_(attention.output.weight)
    return attention


def test_deformable_sampling_known_values_and_masking() -> None:  # TC29
    attention = _transparent(num_levels=2, num_references=2)
    query = torch.rand(1, 3, 2)
    reference = torch.tensor([[[[30.0, 20.0], [50.0, 40.0]]] * 3])
    seen = torch.tensor([[[True, True], [True, False], [False, False]]])
    out = attention(query, reference, [_ramp(s) for s in STRIDES], STRIDES, seen)
    # Points that are not seen count as zero in the average over the references.
    expected = [[40.0, 30.0], [15.0, 10.0], [0.0, 0.0]]
    torch.testing.assert_close(out[0], torch.tensor(expected), atol=1e-3, rtol=0)


def test_offsets_are_in_cells_of_each_level() -> None:
    attention = _transparent(num_levels=2, num_references=1)
    with torch.no_grad():
        attention.offsets.bias.copy_(torch.tensor([1.0, 0.0, 0.0, -0.5]))  # x, y of each level
    reference = torch.tensor([[[[40.0, 35.0]]]])
    out = attention(torch.rand(1, 1, 2), reference, [_ramp(s) for s in STRIDES], STRIDES)
    expected = torch.tensor([40 + 8 / 2, 35 - 0.5 * 32 / 2])
    torch.testing.assert_close(out[0, 0], expected, atol=1e-3, rtol=0)


def _look_up(level: Tensor, x: float, y: float) -> Tensor:
    """Bilinear lookup in ``[C, h, w]``; cell centers are at integers, zeros outside."""
    out = torch.zeros(level.shape[0])
    for i, j in ((i, j) for i in (0, 1) for j in (0, 1)):
        column, row = math.floor(x) + i, math.floor(y) + j
        if 0 <= column < level.shape[2] and 0 <= row < level.shape[1]:
            out += (1 - abs(x - column)) * (1 - abs(y - row)) * level[:, row, column]
    return out


def _slowly(
    a: DeformableAttention, query: Tensor, reference: Tensor, maps: Sequence[Tensor], seen: Tensor
) -> Tensor:
    b, q, dims = query.shape
    heads, levels, refs, points = 2, 2, 3, 4
    offsets = a.offsets(query).view(b, q, heads, levels, refs, points, 2)
    weights = a.weights(query).view(b, q, heads, -1).softmax(-1).view(offsets.shape[:-1])
    out = torch.zeros(b, q, dims)
    values = [a.value(m) for m in maps]
    size = dims // heads
    for index in torch.cartesian_prod(*(torch.arange(n) for n in offsets.shape[:-1])).tolist():
        i, k, head, level, ref, _ = index
        if not seen[i, k, ref]:
            continue
        part = slice(head * size, (head + 1) * size)
        x, y = (
            float((reference[i, k, ref, axis] + 0.5) / STRIDES[level] - 0.5)
            + float(offsets[(*index, axis)])
            for axis in (0, 1)
        )
        out[i, k, part] += weights[tuple(index)] * _look_up(values[level][i, part], x, y)
    result: Tensor = a.output(out)
    return result


def _random_case() -> tuple[DeformableAttention, Tensor, Tensor, list[Tensor], Tensor]:
    torch.manual_seed(0)
    attention = DeformableAttention(8, num_levels=2, num_references=3, num_heads=2, num_points=4)
    nn.init.normal_(attention.offsets.weight)
    nn.init.normal_(attention.weights.weight)
    reference = torch.rand(2, 5, 3, 2) * torch.tensor([96, 64])
    return attention, torch.randn(2, 5, 8), reference, _maps(2, 8), torch.rand(2, 5, 3) > 0.3


def test_it_matches_a_plain_loop() -> None:
    attention, query, reference, maps, seen = _random_case()
    with torch.no_grad():
        out = attention(query, reference, maps, STRIDES, seen)
        expected = _slowly(attention, query, reference, maps, seen)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-4)


def test_unseen_references_may_be_anywhere() -> None:
    attention, query, reference, maps, seen = _random_case()
    out = attention(query, reference, maps, STRIDES, seen)
    reference[~seen] = math.inf
    moved = attention(query, reference, maps, STRIDES, seen)
    moved.sum().backward()
    torch.testing.assert_close(moved, out)
    assert all(p.grad is not None and p.grad.isfinite().all() for p in attention.parameters())


def test_every_head_starts_in_its_own_direction_with_equal_weights() -> None:
    attention = DeformableAttention(16, num_levels=2, num_references=2, num_heads=8, num_points=3)
    assert not attention.offsets.weight.any()
    offsets = attention.offsets.bias.view(8, 2, 2, 3, 2)
    around = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]]
    expected = torch.tensor(around, dtype=torch.float32)
    for point in range(3):
        for level, ref in ((0, 0), (1, 1)):
            start = offsets[:, level, ref, point]
            torch.testing.assert_close(start, (point + 1) * expected, atol=1e-5, rtol=0)
    assert not attention.weights.weight.any()
    assert not attention.weights.bias.any()


def test_mixed_precision_keeps_the_positions_exact() -> None:
    attention = _transparent(num_levels=1, num_references=1)
    # bfloat16 would round 702 to 704 and 101.25 to 101.
    reference = torch.tensor([[[[702.0, 101.25]]]])
    near = torch.tensor([700.0, 100.0])
    level = (_ramp(8, 448, 800) - near[:, None, None]) / 16
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = attention(torch.rand(1, 1, 2), reference, [level], (8,))
    torch.testing.assert_close(
        out[0, 0].float(), (reference[0, 0, 0] - near) / 16, atol=5e-3, rtol=0
    )


def test_dimensions_must_divide_into_heads() -> None:
    with pytest.raises(ConfigError, match=r"10.*num_heads.*4"):
        DeformableAttention(10, num_heads=4)


@pytest.mark.parametrize("bad", [{"num_points": 0}, {"num_levels": 0}, {"num_heads": 0}])
def test_every_count_must_be_positive(bad: dict[str, int]) -> None:
    with pytest.raises(ConfigError, match=next(iter(bad))):
        DeformableAttention(8, **bad)


def test_maps_and_references_must_fit_the_module() -> None:
    attention, query, reference, maps, _ = _random_case()
    with pytest.raises(ValueError, match="2 maps and 3 reference points"):
        attention(query, reference, maps[:1], STRIDES[:1])
    with pytest.raises(ValueError, match="2 maps and 3 reference points"):
        attention(query, reference[:, :, :1], maps, STRIDES)


def test_only_half_precision_features_are_kept_for_the_backward_pass() -> None:
    attention, query, reference, maps, _ = _random_case()
    kept: list[Tensor] = []

    def pack(tensor: Tensor) -> Tensor:
        kept.append(tensor)
        return tensor

    with (
        torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t),
        torch.autocast("cpu", dtype=torch.bfloat16),
    ):
        attention(query, reference, maps, STRIDES)
    sampled = (2 * 2, 8 // 2, 5, 3 * 4)  # [B * heads, C / heads, Q, R * points]
    types = {t.dtype for t in kept if t.shape == sampled}
    assert types == {torch.bfloat16}
