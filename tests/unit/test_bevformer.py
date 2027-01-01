from typing import Any

import pytest
import torch
from torch import Tensor

from omni_vision.components import build
from omni_vision.core.errors import ConfigError
from omni_vision.core.geometry import focal_length, project
from omni_vision.core.types import ViewGeometry
from omni_vision.models.bev.bevformer import CameraAttention, SeenQueries
from omni_vision.models.bev.sampling import cell_centers, is_seen

RANGE = [-20.0, -12.0, -2.0, 20.0, 12.0, 4.0]
SIZE = (64, 128)
STRIDES = (8, 16)


def _encoder(**kw: Any) -> Any:
    torch.manual_seed(0)
    cfg = {"name": "bevformer_v2", "out_channels": 8, "bev_size": [6, 10], "pc_range": RANGE}
    small = {"num_heads": 2, "num_layers": 1, "num_cameras": 3, **kw}
    return build("bev_encoder", {**cfg, **small}, in_channels=8, level_strides=STRIDES)


def _inputs(b: int = 2) -> tuple[list[Tensor], ViewGeometry]:
    ego2img = build("dataset", {"name": "synthetic_multiview", "image_size": SIZE}).ego2img
    ego2img = ego2img.expand(b, 3, 4, 4)
    levels = [torch.rand(b * 3, 8, SIZE[0] // s, SIZE[1] // s) for s in STRIDES]
    return levels, ViewGeometry(ego2img, focal_length(ego2img), SIZE)


def test_packing_the_seen_queries_changes_nothing() -> None:
    """Against running every query on every camera and averaging the cameras that see it."""
    torch.manual_seed(0)
    levels, views = _inputs()
    views.ego2img = views.ego2img[:, [0, 1, 1]]  # nobody looks to the third side
    points = cell_centers((6, 10), RANGE, 4)
    attention = CameraAttention(8, num_levels=2, num_heights=4, num_heads=2, num_points=2)
    for parameter in attention.parameters():
        torch.nn.init.normal_(parameter, std=0.3)
    query = torch.randn(2, 60, 8)
    out = attention(query, levels, STRIDES, SeenQueries.find(points, views))

    pixels, depth = project(points.flatten(0, 2), views.ego2img)
    seen = is_seen(pixels, depth, SIZE).view(2, 3, 60, 4)
    expected = torch.zeros(2, 60, 8)
    for camera in range(3):
        maps = [m.view(2, 3, *m.shape[1:])[:, camera] for m in levels]
        reference = pixels[:, camera].reshape(2, 60, 4, 2)
        one = attention.attention(query, reference, maps, STRIDES, seen[:, camera])
        expected += one * seen[:, camera].any(-1, keepdim=True)
    count = seen.any(-1).sum(1)
    assert set(count.flatten().tolist()) >= {0, 1, 2}
    torch.testing.assert_close(out, expected / count.clamp(min=1)[..., None], atol=1e-5, rtol=1e-4)
    assert not out[count == 0].any()  # not even the bias of the output layer


def test_only_as_many_queries_as_the_busiest_camera_sees_are_kept() -> None:
    _, views = _inputs()
    points = cell_centers((6, 10), RANGE, 4)
    pixels, depth = project(points.flatten(0, 2), views.ego2img)
    hits = is_seen(pixels, depth, SIZE).view(6, 60, 4).any(-1).sum(1)
    found = SeenQueries.find(points, views)
    assert found.index.shape == (6, int(hits.max()))
    assert hits.max() < 60


def test_no_camera_sees_anything() -> None:
    levels, views = _inputs()
    views.ego2img = views.ego2img.clone()
    views.ego2img[..., 2, 3] = -1000  # everything is behind the cameras
    bev = _encoder()(levels, views)
    bev.sum().backward()
    assert bev.isfinite().all()


def test_cells_attend_to_their_neighbors_in_the_map() -> None:
    levels, views = _inputs(1)
    encoder = _encoder().eval()  # its two heads start by looking 1 to 4 cells left and right
    grads = torch.autograd.grad(encoder(levels, views)[0, 0, 2, 4], encoder.queries)[0]
    size = grads.abs().sum(1).view(6, 10)
    cells = (size > 1e-4 * size.max()).nonzero().tolist()
    assert cells == [[2, column] for column in range(9)]


def test_the_position_steers_both_attentions() -> None:
    levels, views = _inputs()
    for part in ("between_cells", "cameras.attention"):
        encoder = _encoder().eval()
        torch.nn.init.normal_(encoder.layers[0].get_submodule(part).weights.weight)
        before = encoder(levels, views)
        torch.nn.init.zeros_(encoder.rows)
        assert not torch.allclose(encoder(levels, views), before), part


def test_every_part_of_a_layer_has_an_effect() -> None:
    levels, views = _inputs()
    parts = [
        "queries",
        "rows",
        "columns",
        "level_embedding",
        "camera_embedding",
        "layers.1.between_cells.value.weight",
    ]
    parts += ["layers.0.cameras.attention.value.weight", "layers.1.feed_forward.0.weight"]
    for name in parts:
        # The offsets and weights start at zero, so a position has no effect without this.
        changed = _encoder(num_layers=2).eval()
        for layer in changed.layers:
            torch.nn.init.normal_(layer.between_cells.weights.weight)
        reference = changed(levels, views)
        with torch.no_grad():
            changed.get_parameter(name).add_(torch.randn_like(changed.get_parameter(name)))
        assert not torch.allclose(changed(levels, views), reference), name


def test_dropout_is_active_only_in_training() -> None:
    levels, views = _inputs()
    encoder = _encoder(dropout=0.5)
    encoder.layers[0].feed_forward.eval()  # it has its own dropout
    assert not torch.equal(encoder(levels, views), encoder(levels, views))
    encoder.eval()
    assert torch.equal(encoder(levels, views), encoder(levels, views))


@pytest.mark.parametrize(
    "bad",
    [
        {"num_layers": 0},
        {"num_heights": 0},
        {"num_cameras": 0},
        {"out_channels": 7},
        {"num_points": 1.5},
        {"num_heads": 2.0},
        {"num_heads": 0},
        {"camera_embedding": "false"},
        {"recompute_layers": "false"},
    ],
)
def test_impossible_settings_are_named(bad: dict[str, Any]) -> None:
    with pytest.raises(ConfigError, match=rf"model\.bev_encoder\.{next(iter(bad))}"):
        _encoder(**bad)


def test_each_camera_has_its_own_embedding() -> None:
    levels, views = _inputs()
    encoder = _encoder().eval()
    before = encoder(levels, views)
    order = [2, 0, 1]
    shuffled = [m.view(2, 3, *m.shape[1:])[:, order].flatten(0, 1) for m in levels]
    moved = ViewGeometry(views.ego2img[:, order], views.focal[:, order], SIZE)
    assert not torch.allclose(encoder(shuffled, moved), before, atol=1e-3)
    with torch.no_grad():  # the embeddings follow their cameras, in both samples
        encoder.camera_embedding.copy_(encoder.camera_embedding[order].clone())
    torch.testing.assert_close(encoder(shuffled, moved), before, atol=1e-5, rtol=1e-4)


def test_the_camera_embedding_fixes_the_number_of_cameras() -> None:
    levels, views = _inputs()
    with pytest.raises(ValueError, match=r"num_cameras.* 6.*got 3.*camera_embedding"):
        _encoder(num_cameras=6)(levels, views)
    without = _encoder(num_cameras=6, camera_embedding=False)
    assert "camera_embedding" not in without.state_dict()
    assert without(levels, views).shape == (2, 8, 6, 10)


def test_the_camera_embedding_is_on_for_six_cameras_by_default() -> None:
    cfg = {"name": "bevformer_v2", "bev_size": [4, 4]}
    encoder = build("bev_encoder", cfg, in_channels=256, level_strides=STRIDES)
    assert encoder.camera_embedding.shape == (6, 256)


def test_every_level_gets_the_camera_and_its_level_embedding() -> None:
    levels, views = _inputs()
    encoder = _encoder()
    seen: list[Any] = []
    encoder.layers[0].register_forward_pre_hook(lambda _, args: seen.extend(args[3]))
    encoder([torch.zeros_like(m) for m in levels], views)
    assert len(seen) == 2
    for level, features in enumerate(seen):
        expected = encoder.camera_embedding.repeat(2, 1) + encoder.level_embedding[level]
        torch.testing.assert_close(features, expected[..., None, None].expand_as(features))


def test_the_camera_embedding_and_the_queries_learn_from_the_cameras() -> None:
    torch.manual_seed(0)
    levels, views = _inputs()
    encoder = _encoder()
    encoder(levels, views).square().mul(torch.rand(8, 1, 1)).sum().backward()
    assert encoder.camera_embedding.grad.any(dim=1).all()

    attention = CameraAttention(8, num_levels=2, num_heights=4, num_heads=2, num_points=2)
    torch.nn.init.normal_(attention.attention.weights.weight)
    query = torch.randn(2, 60, 8, requires_grad=True)
    cells = SeenQueries.find(cell_centers((6, 10), RANGE, 4), views)
    attention(query, levels, STRIDES, cells).sum().backward()
    assert query.grad is not None
    assert query.grad.any()


def test_recomputed_layers_give_the_same_result_and_gradients() -> None:
    results = []
    for recompute in (False, True):
        encoder = _encoder(num_layers=3, recompute_layers=recompute)
        calls: list[int] = []
        encoder.layers[1].register_forward_pre_hook(lambda *_, calls=calls: calls.append(1))
        levels, views = _inputs()
        levels = [level.requires_grad_() for level in levels]
        torch.manual_seed(1)  # the dropout must be the same when a layer runs again
        bev = encoder(levels, views)
        bev.square().sum().backward()
        assert len(calls) == (2 if recompute else 1)
        results.append([bev, *(x.grad for x in (*levels, *encoder.parameters()))])
        with torch.no_grad():
            encoder(levels, views)
        assert len(calls) == (3 if recompute else 2)  # once without gradients
    for plain, recomputed in zip(*results, strict=True):
        assert plain is not None
        torch.testing.assert_close(plain, recomputed)


def test_a_layer_is_the_published_formula() -> None:
    levels, views = _inputs()
    encoder = _encoder().eval()
    layer = encoder.layers[0]
    bev, position = torch.randn(2, 60, 8), torch.randn(60, 8)
    cells = SeenQueries.find(encoder.points, views)
    reference = encoder.grid.view(1, 60, 1, 2).expand(2, -1, -1, -1)
    bev_map = bev.transpose(1, 2).reshape(2, 8, 6, 10)
    x = layer.norms[0](bev + layer.between_cells(bev + position, reference, [bev_map], [1]))
    x = layer.norms[1](x + layer.cameras(x + position, levels, STRIDES, cells))
    x = layer.norms[2](x + layer.feed_forward[3](layer.feed_forward[0](x).relu()))
    torch.testing.assert_close(layer(bev, position, encoder.grid, levels, STRIDES, cells), x)


def test_row_and_column_vectors_belong_to_the_rows_and_columns_of_the_map() -> None:
    levels, views = _inputs()
    encoder = _encoder()
    seen: list[Tensor] = []
    encoder.layers[0].register_forward_pre_hook(lambda _, args: seen.append(args[1].view(6, 10, 8)))
    encoder(levels, views)
    with torch.no_grad():
        encoder.rows[2] += 1
        encoder.columns[:, 7] += 1
    encoder(levels, views)
    changed = seen[0] != seen[1]
    assert changed[..., :4].any(-1).nonzero().tolist() == [[2, column] for column in range(10)]
    assert changed[..., 4:].any(-1).nonzero().tolist() == [[row, 7] for row in range(6)]


@pytest.mark.parametrize("part", ["between_cells", "cameras"])
def test_dropout_follows_both_attentions(part: str) -> None:
    levels, views = _inputs()
    layer = _encoder(dropout=0.5).layers[0]
    after: list[Tensor] = []
    layer.dropout.register_forward_pre_hook(lambda _, args: after.append(args[0]))
    produced: list[Tensor] = []
    layer.get_submodule(part).register_forward_hook(lambda _, __, out: produced.append(out))
    encoder = _encoder()
    cells = SeenQueries.find(encoder.points, views)
    layer(torch.randn(2, 60, 8), torch.randn(60, 8), encoder.grid, levels, STRIDES, cells)
    assert any(tensor is produced[0] for tensor in after)
