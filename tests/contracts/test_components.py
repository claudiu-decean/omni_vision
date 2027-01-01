"""The same tests for every registered component of a group (AC2.2).

A new component must be added to ``CASES``: ``test_every_component_has_a_case`` fails until it is.
"""

import itertools
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import onnxruntime as ort
import pytest
import torch
from torch import Tensor, nn

from omni_vision.components import available, build
from omni_vision.core.boxes import encode_boxes
from omni_vision.core.contracts import (
    BEV_ENCODER,
    ENCODER,
    EXTRA_ENCODER,
    IMAGE_ENCODER,
    MULTILEVEL_NECK,
    NECK,
    TEMPORAL,
    check_contract,
)
from omni_vision.core.geometry import focal_length, project, rigid_transform
from omni_vision.core.types import ViewGeometry
from omni_vision.export.coreml import UNITS, convert, load, predict
from omni_vision.export.wrapper import check_parity

BEV: dict[str, Any] = {
    "out_channels": 12,
    "bev_size": [6, 10],
    "pc_range": [-20, -12, -2, 20, 12, 4],
}
CASES: dict[str, dict[str, dict[str, Any]]] = {
    "modality": {
        "timm_image": {"model_name": "convnext_atto", "pretrained": False},
        "dummy_lidar": {"in_channels": 5, "out_channels": 8},
    },
    "neck": {"fpn_lite": {"out_channels": 16}, "fpn": {"out_channels": 16}},
    "bev_encoder": {
        "ipm": BEV,
        # With its camera embedding, the order matters: see tests/unit/test_bevformer.py.
        "bevformer_v2": {**BEV, "num_heads": 4, "num_layers": 2, "camera_embedding": False},
    },
    "head": {
        "deformable_detr_3d": {"num_queries": 7, "num_layers": 2, "num_heads": 2},
    },
    "matcher": {"hungarian_3d": {}},
    "temporal": {"warp_concat": {"history": [-2, -1]}},
    "metric": {"nuscenes_detection": {}},
}
STRIDES = (8, 16, 32, 64)
PYRAMID = (4, 8, 16, 32)
SIZES = [(64, 96), (448, 800)]  # the stride-64 level of the second is wider than the image


def _build(group: str, name: str, **extra: Any) -> Any:
    return build(group, {"name": name, **CASES[group][name]}, **extra)


def _ceil(size: int, stride: int) -> int:
    return -(-size // stride)


@pytest.mark.parametrize("group", CASES)
def test_every_component_has_a_case(group: str) -> None:  # TC15
    assert sorted(CASES[group]) == available(group)


@pytest.mark.parametrize("name", CASES["modality"])
def test_encoder_contract(name: str) -> None:
    encoder = _build("modality", name)
    check_contract(encoder, ENCODER, path="model.encoders", name=name)
    if encoder.modality != "image":
        check_contract(encoder, EXTRA_ENCODER, path="model.encoders", name=name)
        channels = CASES["modality"][name]["in_channels"]
        assert encoder(torch.rand(2, channels, 64, 96)).shape[:2] == (2, encoder.out_channels)
        return
    check_contract(encoder, IMAGE_ENCODER, path="model.encoders", name=name)
    maps = encoder(torch.rand(2, 3, 64, 96))
    assert [tuple(m.shape) for m in maps] == [
        (2, c, 64 // s, 96 // s) for c, s in zip(encoder.channels, encoder.strides, strict=True)
    ]


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("name", CASES["neck"])
def test_neck_contract(name: str, size: tuple[int, int]) -> None:
    h, w = size
    channels = [4, 8, 16, 32]
    neck = _build("neck", name, in_channels=channels)
    check_contract(neck, NECK, path="model.neck", name=name)
    pyramid = [torch.rand(2, c, h // s, w // s) for c, s in zip(channels, PYRAMID, strict=True)]
    f = neck(pyramid)
    assert f.dense.shape == (2, neck.out_channels, h // 16, w // 16)
    assert f.summary.shape == (2, neck.summary_channels)
    if hasattr(neck, "level_strides"):
        check_contract(neck, MULTILEVEL_NECK, path="model.neck", name=name)
        assert [tuple(m.shape) for m in f.levels] == [
            (2, neck.out_channels, _ceil(h, s), _ceil(w, s)) for s in neck.level_strides
        ]


def _inputs(size: tuple[int, int], b: int = 2, n: int = 3) -> tuple[list[Tensor], ViewGeometry]:
    cfg = {"name": "synthetic_multiview", "cameras": n, "image_size": size}
    # Each sample has its own cameras: the car of sample i is turned by i * 0.7 rad.
    turn = [
        rigid_transform([math.cos(i * 0.35), 0, 0, math.sin(i * 0.35)], [0, 0, 0]) for i in range(b)
    ]
    ego2img = build("dataset", cfg).ego2img @ torch.stack(turn).float()[:, None]
    levels = [torch.rand(b * n, 16, _ceil(size[0], s), _ceil(size[1], s)) for s in STRIDES]
    return levels, ViewGeometry(ego2img, focal_length(ego2img), size)


def _bev(name: str) -> Any:
    torch.manual_seed(0)
    return _build("bev_encoder", name, in_channels=16, level_strides=STRIDES)


def _mix(encoder: Any) -> Tensor:
    """Random channel weights: after a layer norm, the plain sum over the channels is constant."""
    generator = torch.Generator().manual_seed(1)
    return torch.randn(encoder.out_channels, 1, 1, generator=generator)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("name", CASES["bev_encoder"])
def test_bev_encoder_contract(name: str, size: tuple[int, int]) -> None:
    encoder = _bev(name)
    check_contract(encoder, BEV_ENCODER, path="model.bev_encoder", name=name)
    levels, views = _inputs(size)
    for level in levels:
        level.requires_grad_()
    with torch.no_grad():  # some layers start at zero, which stops the gradients behind them
        for parameter in encoder.parameters():
            parameter += 0.01 * torch.randn_like(parameter)
    bev = encoder(levels, views)
    assert bev.shape == (2, encoder.out_channels, *encoder.bev_size)
    assert bev.isfinite().all()
    (bev * _mix(encoder)).sum().backward()
    unused = [n for n, p in encoder.named_parameters() if p.grad is None or not p.grad.any()]
    assert not unused
    assert all(level.grad is not None and level.grad.any() for level in levels)


@pytest.mark.parametrize("name", CASES["bev_encoder"])
def test_bev_encoder_keeps_samples_apart_and_ignores_the_camera_order(name: str) -> None:
    encoder = _bev(name).eval()
    levels, views = _inputs(SIZES[0])
    bev = encoder(levels, views)

    order = [2, 0, 1]
    shuffled = [m.view(2, 3, *m.shape[1:])[:, order].flatten(0, 1) for m in levels]
    moved = ViewGeometry(views.ego2img[:, order], views.focal[:, order], views.image_size)
    torch.testing.assert_close(encoder(shuffled, moved), bev, atol=1e-5, rtol=1e-4)

    second = ViewGeometry(views.ego2img[1:], views.focal[1:], views.image_size)
    alone = encoder([m[3:] for m in levels], second)
    torch.testing.assert_close(alone, bev[1:], atol=1e-5, rtol=1e-4)
    assert not torch.allclose(bev[0], bev[1])


@pytest.mark.parametrize("name", CASES["bev_encoder"])
def test_bev_encoder_accepts_cells_that_no_camera_sees(name: str) -> None:
    levels, views = _inputs(SIZES[0], n=3)
    one = ViewGeometry(views.ego2img[:, :1], views.focal[:, :1], views.image_size)
    bev = _bev(name)([m[:2] for m in levels], one)
    assert bev.isfinite().all()


@pytest.mark.parametrize("name", CASES["bev_encoder"])
def test_a_bev_cell_depends_most_on_the_camera_that_sees_it(name: str) -> None:
    """Finds mirrored or transposed maps and mixed-up cameras, which have the right shape."""
    encoder = _bev(name).eval()
    levels, views = _inputs(SIZES[0])
    for level in levels:
        level.requires_grad_()
    bev = encoder(levels, views)
    (rows, columns), (x0, y0, z0, x1, y1, z1) = encoder.bev_size, encoder.pc_range
    cells = (bev * _mix(encoder)).sum(1)
    right = []
    for sample, row, column in itertools.product(range(2), range(rows), range(columns)):
        x, y = x0 + (column + 0.5) * (x1 - x0) / columns, y0 + (row + 0.5) * (y1 - y0) / rows
        pillar = torch.tensor([[x, y, z0 + (z1 - z0) * k / 20] for k in range(21)])
        pixels, depth = project(pillar, views.ego2img[sample])
        inside = (pixels >= 0) & (pixels < torch.tensor([96, 64]))
        seen = (inside.all(-1) & (depth > 0)).any(-1)
        if seen.sum() != 1:
            continue
        grads = torch.autograd.grad(cells[sample, row, column], levels, retain_graph=True)
        per_camera = torch.stack([g.abs().sum((1, 2, 3)) for g in grads]).sum(0)
        right.append(int(per_camera.argmax()) == sample * 3 + int(seen.int().argmax()))
    assert len(right) > 40
    # Attention between cells may move a few of them.
    assert sum(right) >= 0.9 * len(right)


@pytest.mark.parametrize("name", CASES["head"])
def test_detection_head_contract(name: str) -> None:
    torch.manual_seed(0)
    where = {"bev_size": (6, 10), "pc_range": tuple(map(float, BEV["pc_range"]))}
    head = _build("head", name, in_channels=16, num_classes=4, **where)
    bev = torch.rand(2, 16, 6, 10, requires_grad=True)
    out = head(bev)
    layers, batch, queries = out["logits"].shape[:3]
    assert batch == 2
    assert out["logits"].shape == (layers, 2, queries, 4)
    assert out["boxes"].shape == (layers, 2, queries, 10)
    (out["logits"].sin().sum() + out["boxes"].sin().sum()).backward()
    assert bev.grad is not None
    assert bev.grad.any()
    assert not [n for n, p in head.named_parameters() if p.grad is None]

    head.eval()
    together, alone = head(bev), head(bev[1:])
    for key, value in together.items():
        torch.testing.assert_close(value[:, 1:], alone[key], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("name", CASES["matcher"])
def test_matcher_contract(name: str) -> None:
    generator = torch.Generator().manual_seed(0)
    boxes = encode_boxes(torch.rand(6, 9, generator=generator) + 1)
    order = torch.tensor([4, 0, 3])
    labels = torch.tensor([1, 0, 1])
    scores = torch.full((6, 2), -4.0)
    scores[order, labels] = 4.0
    queries, objects = _build("matcher", name)(scores, boxes, labels, boxes[order])
    assert queries[objects.argsort()].tolist() == order.tolist()


@pytest.mark.parametrize("name", CASES["temporal"])
def test_temporal_contract(name: str) -> None:
    torch.manual_seed(0)
    pc_range = tuple(map(float, BEV["pc_range"]))
    fusion = _build("temporal", name, in_channels=12, pc_range=pc_range)
    check_contract(fusion, TEMPORAL, path="model.temporal", name=name)
    bev, history = torch.rand(2, 12, 6, 10, requires_grad=True), torch.rand(2, 2, 12, 6, 10)
    motion = torch.eye(4).expand(2, 2, 4, 4)
    valid = torch.tensor([[False, True], [True, True]])
    out = fusion(bev, history, motion, valid)
    assert out.shape == (2, fusion.out_channels, 6, 10)
    out.sin().sum().backward()
    assert bev.grad is not None
    assert bev.grad.any()
    assert not [n for n, p in fusion.named_parameters() if p.grad is None]

    torch.testing.assert_close(fusion(bev[1:], history[1:], motion[1:], valid[1:]), out[1:])
    unused = history.clone()
    unused[0, 0] += 1
    torch.testing.assert_close(fusion(bev, unused, motion, valid), out)


@pytest.mark.parametrize("name", CASES["metric"])
def test_metric_contract(name: str) -> None:
    metric = _build("metric", name)
    boxes = torch.tensor([[5.0, 0, 0, 2, 4, 1, 0, 0, 0]])
    truth = {"boxes": boxes, "labels": torch.tensor([0])}
    metric.update([{**truth, "scores": torch.tensor([0.9])}], [truth])
    values = metric.compute()
    assert values
    assert all(isinstance(k, str) and v.ndim == 0 for k, v in values.items())


class _Call(nn.Module):
    """A component as a module with tensors in and a tuple of tensors out."""

    def __init__(self, component: nn.Module, call: Callable[..., tuple[Tensor, ...]]) -> None:
        super().__init__()
        self.component = component
        self.call = call

    def forward(self, *inputs: Tensor) -> tuple[Tensor, ...]:
        return self.call(self.component, *inputs)


def _neck_case(name: str) -> tuple[nn.Module, list[tuple[Tensor, ...]]]:
    channels = [4, 8, 16, 32]

    def call(neck: Any, *pyramid: Tensor) -> tuple[Tensor, ...]:
        f = neck(list(pyramid))
        # `dense` can be one of the levels, and CoreML names a tensor only once.
        others = (level for level in f.levels or [] if level is not f.dense)
        return (f.dense, f.summary, *others)

    pyramid = [torch.rand(2, c, 64 // s, 96 // s) for c, s in zip(channels, PYRAMID, strict=True)]
    return _Call(_build("neck", name, in_channels=channels), call), [tuple(pyramid)]


def _bev_encoder_case(name: str) -> tuple[nn.Module, list[tuple[Tensor, ...]]]:
    size = SIZES[0]

    def call(encoder: Any, ego2img: Tensor, *levels: Tensor) -> tuple[Tensor, ...]:
        return (encoder(list(levels), ViewGeometry(ego2img, focal_length(ego2img), size)),)

    levels, views = _inputs(size)
    # Traced with narrow cameras: a number of cells fixed by tracing is then too small for the next.
    zoom = torch.diag(torch.tensor([2.0, 2.0, 1.0, 1.0]))
    zoom[:2, 2] = -torch.tensor([size[1], size[0]]) / 2
    blind = views.ego2img.clone()
    blind[..., 2, 3] = -1000  # everything is behind the cameras
    rigs = (zoom @ views.ego2img, views.ego2img, blind)
    return _Call(_bev(name), call), [(rig, *levels) for rig in rigs]


def _temporal_case(name: str) -> tuple[nn.Module, list[tuple[Tensor, ...]]]:
    pc_range = tuple(map(float, BEV["pc_range"]))
    fusion = _build("temporal", name, in_channels=12, pc_range=pc_range)
    maps = torch.rand(2, 12, 6, 10), torch.rand(2, 2, 12, 6, 10)
    motion = rigid_transform([0.9, 0, 0, 0.436], [3, -2, 0]).float()
    examples: list[tuple[Tensor, ...]] = [
        (*maps, torch.eye(4).repeat(2, 2, 1, 1), torch.ones(2, 2, dtype=torch.bool)),
        (*maps, motion.repeat(2, 2, 1, 1), torch.tensor([[False, True], [False, False]])),
    ]
    return _Call(fusion, lambda module, *inputs: (module(*inputs),)), examples


def _head_case(name: str) -> tuple[nn.Module, list[tuple[Tensor, ...]]]:
    where = {"bev_size": (6, 10), "pc_range": tuple(map(float, BEV["pc_range"]))}
    head = _build("head", name, in_channels=16, num_classes=4, **where)

    def call(head: Any, bev: Tensor) -> tuple[Tensor, ...]:
        out = head(bev)
        return out["logits"], out["boxes"]

    return _Call(head, call), [(torch.rand(2, 16, 6, 10),)]


EXPORTS = {
    "neck": _neck_case,
    "bev_encoder": _bev_encoder_case,
    "temporal": _temporal_case,
    "head": _head_case,
}


@pytest.mark.parametrize(("group", "name"), [(g, n) for g in EXPORTS for n in CASES[g]])
def test_component_exports_to_onnx(group: str, name: str, tmp_path: Path) -> None:  # TC3
    """Traced with the first example; the same file must be right for the others (ADR-0007)."""
    torch.manual_seed(0)
    module, examples = EXPORTS[group](name)
    module.eval()
    with torch.no_grad():
        for parameter in module.parameters():  # some layers start at zero, which hides errors
            parameter.add_(0.01 * torch.randn_like(parameter))
        program = torch.export.export(module, examples[0])
        path = tmp_path / "component.onnx"
        torch.onnx.export(program, (), path, dynamo=True, opset_version=18, verbose=False)
        expected = [module(*example) for example in examples]
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    names = [i.name for i in session.get_inputs()]
    for example, want in zip(examples, expected, strict=True):
        inputs = {n: x.numpy() for n, x in zip(names, example, strict=True)}
        got = [torch.from_numpy(x) for x in session.run(None, inputs)]
        torch.testing.assert_close(got, list(want), atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(sys.platform != "darwin", reason="CoreML needs macOS")
@pytest.mark.filterwarnings("ignore")  # coremltools emits its own deprecation warnings
@pytest.mark.parametrize(("group", "name"), [(g, n) for g in EXPORTS for n in CASES[g]])
def test_component_exports_to_coreml(group: str, name: str, tmp_path: Path) -> None:  # TC16
    """On the CPU alone and on all units: each has faults that the other does not show."""
    torch.manual_seed(0)
    module, examples = EXPORTS[group](name)
    module.eval()
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.add_(0.01 * torch.randn_like(parameter))
        if group == "bev_encoder":
            module.get_submodule("component").static_shapes = True  # type: ignore[assignment]
        expected = [module(*example) for example in examples]
    inputs = [f"x{i}" for i in range(len(examples[0]))]
    outputs = [f"y{i}" for i in range(len(expected[0]))]
    path = tmp_path / "component.mlpackage"
    convert(module, examples[0], inputs, outputs, path, fp16=False)
    for units in UNITS:
        model = load(path, units)
        for example, want in zip(examples, expected, strict=True):
            got = predict(model, dict(zip(inputs, example, strict=True)), outputs)
            wanted = {n: w.numpy() for n, w in zip(outputs, want, strict=True)}
            check_parity(wanted, got, absolute=1e-3)
