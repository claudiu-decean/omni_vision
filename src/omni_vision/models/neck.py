"""Necks (registry group ``neck``): backbone pyramid -> :class:`Features`."""

from __future__ import annotations

from collections.abc import Sequence

import torch.nn.functional as nnf
from torch import Tensor, nn

from omni_vision.core.contracts import PYRAMID_STRIDES
from omni_vision.core.errors import ConfigError
from omni_vision.core.registry import register
from omni_vision.core.types import Features


@register("neck", "fpn_lite")
class FpnLiteNeck(nn.Module):
    """Top-down merge of the stride-32 stage into stride 16, plus a pooled summary.

    ``dense``: [B, out_channels, H/16, W/16]. ``summary``: [B, in_channels[-1]], the
    layer-normed global average of the last stage.
    """

    def __init__(self, in_channels: Sequence[int], out_channels: int = 512) -> None:
        super().__init__()
        if len(in_channels) != 4:
            raise ValueError(f"fpn_lite needs 4 backbone stages, got {len(in_channels)}")
        c16, c32 = in_channels[2], in_channels[3]
        self.out_channels = out_channels
        self.summary_channels = c32
        self.lat16 = nn.Conv2d(c16, out_channels, 1)
        self.lat32 = nn.Conv2d(c32, out_channels, 1)
        self.smooth = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(1, out_channels),
            nn.GELU(),
        )
        self.summary_norm = nn.LayerNorm(c32)

    def forward(self, pyramid: list[Tensor]) -> Features:
        s16, s32 = pyramid[2], pyramid[3]
        top = nnf.interpolate(self.lat32(s32), size=s16.shape[-2:], mode="nearest")
        dense = self.smooth(self.lat16(s16) + top)
        summary = self.summary_norm(s32.mean(dim=(2, 3)))
        return Features(dense=dense, summary=summary, pyramid=pyramid)


@register("neck", "fpn")
class FpnNeck(nn.Module):
    """Feature pyramid network with ``num_levels`` maps, for models that need several scales.

    It uses the backbone stages from ``start`` on; each level past the last stage halves the one
    before. ``dense`` is the stride-16 level and ``summary`` is the one of ``fpn_lite``.
    Without ``summary_norm`` the summary is the plain average. If no task reads the summary, turn
    it off: DDP stops at weights that get no gradient.
    """

    def __init__(
        self,
        in_channels: Sequence[int],
        out_channels: int = 256,
        start: int = 1,
        num_levels: int = 4,
        summary_norm: bool = True,
    ) -> None:
        super().__init__()
        if not 0 <= start <= 2:
            raise ConfigError(f"model.neck.start must be 0, 1 or 2 (stride 16), got {start}")
        used = in_channels[start:]
        if num_levels < len(used):
            raise ConfigError(
                f"model.neck.num_levels must be at least {len(used)} with start={start}, "
                f"to use every later backbone stage, got {num_levels}"
            )
        self.out_channels = out_channels
        self.summary_channels = in_channels[-1]
        self.level_strides = tuple(PYRAMID_STRIDES[start] * 2**i for i in range(num_levels))
        self.start = start
        self.lateral = nn.ModuleList(nn.Conv2d(c, out_channels, 1) for c in used)
        self.smooth = nn.ModuleList(self._conv(out_channels, 1) for _ in used)
        # Their cells are centered a quarter of a cell to the upper left of where a cell of that
        # stride should be, as in other feature pyramids. The weights can make up for it.
        self.extra = nn.ModuleList(
            self._conv(out_channels, 2) for _ in range(num_levels - len(used))
        )
        self.summary_norm = nn.LayerNorm(in_channels[-1]) if summary_norm else nn.Identity()

    @staticmethod
    def _conv(channels: int, stride: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(channels, channels, 3, stride=stride, padding=1), nn.GroupNorm(1, channels)
        )

    def forward(self, pyramid: list[Tensor]) -> Features:
        maps = [lat(s) for lat, s in zip(self.lateral, pyramid[self.start :], strict=True)]
        for i in range(len(maps) - 1, 0, -1):
            up = nnf.interpolate(maps[i], size=maps[i - 1].shape[-2:], mode="nearest")
            maps[i - 1] = maps[i - 1] + up
        levels = [smooth(m) for smooth, m in zip(self.smooth, maps, strict=True)]
        for conv in self.extra:
            levels.append(conv(levels[-1]))
        summary = self.summary_norm(pyramid[-1].mean(dim=(2, 3)))
        dense = levels[self.level_strides.index(16)]
        return Features(dense=dense, summary=summary, pyramid=pyramid, levels=levels)
