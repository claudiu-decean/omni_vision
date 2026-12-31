from typing import Any

import pytest
import torch

from omni_vision.core.errors import ConfigError
from omni_vision.core.registry import build
from omni_vision.models.fusion import SumFusion
from omni_vision.models.neck import FpnLiteNeck

CHANNELS = [8, 16, 32, 64]


def _pyramid(b: int = 2, h: int = 64, w: int = 96) -> list[torch.Tensor]:
    return [torch.rand(b, c, h // s, w // s) for c, s in zip(CHANNELS, (4, 8, 16, 32), strict=True)]


def test_neck_dense_stride16_and_summary_dim() -> None:  # TC9
    neck = build("neck", {"name": "fpn_lite", "out_channels": 24}, in_channels=CHANNELS)
    assert isinstance(neck, FpnLiteNeck)
    pyr = _pyramid()
    f = neck(pyr)
    assert f.dense.shape == (2, 24, 64 // 16, 96 // 16)
    assert f.summary.shape == (2, CHANNELS[-1])
    assert neck.out_channels == 24
    assert neck.summary_channels == CHANNELS[-1]
    assert f.pyramid is pyr


def test_neck_needs_four_stages() -> None:
    with pytest.raises(ValueError, match="4 backbone stages"):
        FpnLiteNeck(in_channels=[8, 16], out_channels=4)


def test_sum_fusion_projects_and_adds_extra_modalities() -> None:
    fusion = build("fusion", {"name": "sum"}, out_channels=6, in_channels={"lidar": 3})
    assert isinstance(fusion, SumFusion)
    dense = torch.zeros(2, 6, 4, 5)
    out = fusion(dense, {"lidar": torch.rand(2, 3, 4, 5)})
    assert out.shape == dense.shape
    assert not torch.equal(out, dense)
    # no extra modalities present -> unchanged
    assert torch.equal(fusion(dense, {}), dense)


def test_sum_fusion_resizes_mismatched_grid() -> None:
    fusion = SumFusion(out_channels=6, in_channels={"lidar": 3})
    out = fusion(torch.zeros(1, 6, 4, 5), {"lidar": torch.rand(1, 3, 8, 10)})
    assert out.shape == (1, 6, 4, 5)


@pytest.mark.parametrize(
    ("start", "levels", "strides"),
    [(1, 4, (8, 16, 32, 64)), (2, 2, (16, 32)), (0, 6, (4, 8, 16, 32, 64, 128))],
)
def test_fpn_levels_match_their_strides(start: int, levels: int, strides: tuple[int, ...]) -> None:
    cfg = {"name": "fpn", "out_channels": 12, "start": start, "num_levels": levels}
    neck = build("neck", cfg, in_channels=CHANNELS)
    assert neck.level_strides == strides
    pyr = _pyramid(h=128, w=256)
    f = neck(pyr)
    assert [tuple(m.shape) for m in f.levels] == [(2, 12, 128 // s, 256 // s) for s in strides]
    assert f.dense is f.levels[strides.index(16)]
    assert f.summary.shape == (2, neck.summary_channels)
    assert f.pyramid is pyr


def test_fpn_passes_context_down_but_not_up() -> None:
    neck = build("neck", {"name": "fpn", "out_channels": 8}, in_channels=CHANNELS)
    pyr = _pyramid()
    before = neck(pyr).levels
    deep, shallow = [*pyr[:3], pyr[3] + 1], [pyr[0], pyr[1] + 1, *pyr[2:]]
    assert [not torch.equal(a, b) for a, b in zip(before, neck(deep).levels, strict=True)] == [
        True, True, True, True,
    ]  # fmt: skip
    assert [not torch.equal(a, b) for a, b in zip(before, neck(shallow).levels, strict=True)] == [
        True, False, False, False,
    ]  # fmt: skip


@pytest.mark.parametrize("bad", [{"start": 3}, {"start": -1}, {"num_levels": 2}])
def test_fpn_rejects_levels_it_cannot_build(bad: dict[str, int]) -> None:
    with pytest.raises(ConfigError, match=r"model\.neck\.(start|num_levels)"):
        build("neck", {"name": "fpn", **bad}, in_channels=CHANNELS)


def test_fpn_has_a_summary_norm_by_default() -> None:
    neck: Any = build("neck", {"name": "fpn", "out_channels": 8}, in_channels=CHANNELS)
    assert isinstance(neck.summary_norm, torch.nn.LayerNorm)


def test_fpn_without_the_summary_norm_has_no_unused_weights() -> None:
    neck = build(
        "neck", {"name": "fpn", "out_channels": 8, "summary_norm": False}, in_channels=CHANNELS
    )
    pyramid = [torch.rand(2, c, 32 // 2**i, 32 // 2**i) for i, c in enumerate(CHANNELS)]
    f = neck(pyramid)
    torch.testing.assert_close(f.summary, pyramid[-1].mean(dim=(2, 3)))
    total: torch.Tensor = torch.stack([level.sum() for level in f.levels]).sum()
    total.backward()  # type: ignore[no-untyped-call]
    assert not [n for n, p in neck.named_parameters() if p.grad is None]
