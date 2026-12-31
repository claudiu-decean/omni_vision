from typing import Any

import pytest
import torch
from torch import Tensor

from omni_vision.components import build
from omni_vision.core.boxes import decode_boxes
from omni_vision.core.errors import ConfigError

RANGE = (-20.0, -12.0, -2.0, 20.0, 12.0, 4.0)
LOW, SPAN = torch.tensor(RANGE[:3]), torch.tensor([40.0, 24.0, 6.0])


def _head(**kw: Any) -> Any:
    torch.manual_seed(0)
    cfg = {"name": "deformable_detr_3d", "num_queries": 5, "num_layers": 3, "num_heads": 2, **kw}
    return build("head", cfg, in_channels=8, bev_size=(6, 10), pc_range=RANGE, num_classes=4)


def _set_steps(head: Any, *steps: list[float]) -> None:
    """What each layer adds to the box, whatever the query is."""
    for branch, step in zip(head.boxes, steps, strict=True):
        torch.nn.init.zeros_(branch[-1].weight)
        with torch.no_grad():
            branch[-1].bias.copy_(torch.tensor(step))


def test_detector_output_shapes_per_layer() -> None:  # TC27
    out = _head()(torch.rand(2, 8, 6, 10))
    assert out["logits"].shape == (3, 2, 5, 4)
    assert out["boxes"].shape == (3, 2, 5, 10)
    assert decode_boxes(out["boxes"]).shape == (3, 2, 5, 9)
    centers = out["boxes"][..., :3]
    assert ((centers > LOW) & (centers < LOW + SPAN)).all()


def test_scores_start_low_and_boxes_at_the_reference_points() -> None:
    head = _head().eval()
    out = head(torch.rand(1, 8, 6, 10))
    assert float(out["logits"].detach().sigmoid().mean()) == pytest.approx(0.01, abs=0.01)
    start = LOW + SPAN * head.reference(head.positions).sigmoid()
    torch.testing.assert_close(out["boxes"][..., :3], start.expand(3, 1, 5, 3))


def test_each_layer_refines_the_box_of_the_one_before() -> None:
    head = _head().eval()
    first, second, third = ([0.0] * 10 for _ in range(3))
    first[0], second[1], third[2], third[4], first[9] = 1.0, -2.0, 0.5, 7.0, 3.0
    _set_steps(head, first, second, third)
    boxes = head(torch.rand(1, 8, 6, 10))["boxes"][:, 0]
    start = head.reference(head.positions)
    steps = torch.tensor([[1.0, 0.0, 0.0], [1.0, -2.0, 0.0], [1.0, -2.0, 0.5]])
    expected = LOW + SPAN * (start + steps[:, None]).sigmoid()
    torch.testing.assert_close(boxes[..., :3], expected, atol=1e-3, rtol=0)
    # The other values are not refined: each layer predicts them anew.
    assert boxes[..., 4].tolist() == [[0.0] * 5, [0.0] * 5, [7.0] * 5]
    assert boxes[..., 9].tolist() == [[3.0] * 5, [0.0] * 5, [0.0] * 5]


def test_a_layer_does_not_train_the_boxes_before_it() -> None:
    head = _head()
    head(torch.rand(1, 8, 6, 10))["boxes"][2].sum().backward()
    assert [bool(branch[-1].bias.grad.any()) for branch in head.boxes] == [False, False, True]
    assert not head.reference.bias.grad.any()


@pytest.mark.parametrize("layer", [0, 1])
def test_a_query_looks_at_the_bev_around_its_box(layer: int) -> None:
    """Rows are ego y and columns are ego x, and a later layer looks where the box has moved."""
    head = _head(num_layers=2, num_points=1).eval()  # looks one cell to the left and right
    torch.nn.init.zeros_(head.reference.weight)  # all start in the center, x = 0 and y = 0
    torch.nn.init.zeros_(head.reference.bias)
    move = torch.tensor([13.0 + 20, -7.0 + 12]) / SPAN[:2]  # to column 8.25, row 1.25
    _set_steps(head, [*torch.logit(move).tolist(), *[0.0] * 8], [0.0] * 10)
    seen: list[Tensor] = []
    attention = head.layers[layer].look
    attention.register_forward_pre_hook(lambda _, args: seen.append(args[1]))
    bev = torch.rand(1, 8, 6, 10, requires_grad=True)
    out = head(bev)
    column, row = (4.5, 2.5) if layer == 0 else (7.75, 0.75)
    expected = torch.tensor([column, row]).expand(1, 5, 1, 2)
    torch.testing.assert_close(seen[0], expected, atol=1e-4, rtol=0)
    if layer == 0:
        grad = torch.autograd.grad(out["logits"][0].square().sum(), bev)[0].abs().sum((0, 1))
        cells = (grad > 1e-4 * grad.max()).nonzero().tolist()
        assert cells == [[r, c] for r in (2, 3) for c in (3, 4, 5, 6)]


def test_a_decoder_layer_is_the_published_formula() -> None:
    head = _head().eval()
    layer = head.layers[0]
    torch.nn.init.normal_(layer.look.weights.weight)
    query, position = torch.randn(2, 5, 8), torch.randn(2, 5, 8)
    reference, bev = torch.rand(2, 5, 1, 2) * 5, torch.randn(2, 8, 6, 10)
    asked = query + position
    x = layer.norms[0](query + layer.between_queries(asked, asked, query, need_weights=False)[0])
    x = layer.norms[1](x + layer.look(x + position, reference, [bev], [1]))
    first, last = layer.feed_forward[0], layer.feed_forward[3]
    x = layer.norms[2](x + last(first(x).relu()))
    torch.testing.assert_close(layer(query, position, reference, bev), x)


def test_box_centers_are_exact_under_mixed_precision() -> None:
    head = _head().eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        boxes = head(torch.rand(1, 8, 6, 10))["boxes"]
        start = head.reference(head.positions)
    assert start.dtype == torch.bfloat16
    assert boxes.dtype == torch.float32
    # Only what the layer predicts is rounded. A rounded sigmoid would move a box by up to 8 cm.
    expected = LOW + SPAN * start.float().sigmoid()
    torch.testing.assert_close(boxes[0, 0, :, :3], expected, atol=1e-4, rtol=0)


@pytest.mark.parametrize("bad", [{"num_queries": 0}, {"num_layers": 0}, {"num_layers": 1.5}])
def test_impossible_settings_are_named(bad: dict[str, Any]) -> None:
    with pytest.raises(ConfigError, match=rf"head\.{next(iter(bad))}"):
        _head(**bad)


def test_the_heads_must_divide_the_channels() -> None:
    with pytest.raises(ConfigError, match="num_heads=3"):
        _head(num_heads=3)
