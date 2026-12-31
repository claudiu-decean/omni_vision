"""The same tests for every registered component of a group (AC2.2).

A new component must be added to ``CASES``: ``test_every_component_has_a_case`` fails until it is.
"""

from typing import Any

import pytest
import torch
from torch import Tensor

from omni_vision.components import available, build
from omni_vision.core.contracts import (
    BEV_ENCODER,
    ENCODER,
    IMAGE_ENCODER,
    MULTILEVEL_NECK,
    NECK,
    check_contract,
)
from omni_vision.core.geometry import focal_length
from omni_vision.core.types import ViewGeometry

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
    "bev_encoder": {"ipm": BEV},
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


def test_image_encoder_contract() -> None:
    encoder = _build("modality", "timm_image")
    check_contract(encoder, {**ENCODER, **IMAGE_ENCODER}, path="model", name="timm_image")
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
    ego2img = build("dataset", cfg).ego2img.expand(b, n, 4, 4)
    levels = [torch.rand(b * n, 16, _ceil(size[0], s), _ceil(size[1], s)) for s in STRIDES]
    return levels, ViewGeometry(ego2img, focal_length(ego2img), size)


def _bev(name: str) -> Any:
    torch.manual_seed(0)
    return _build("bev_encoder", name, in_channels=16, level_strides=STRIDES)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("name", CASES["bev_encoder"])
def test_bev_encoder_contract(name: str, size: tuple[int, int]) -> None:
    encoder = _bev(name)
    check_contract(encoder, BEV_ENCODER, path="model.bev_encoder", name=name)
    levels, views = _inputs(size)
    for level in levels:
        level.requires_grad_()
    bev = encoder(levels, views)
    assert bev.shape == (2, encoder.out_channels, *encoder.bev_size)
    assert bev.isfinite().all()
    bev.square().sum().backward()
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
