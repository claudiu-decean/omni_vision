"""Necks (registry group ``neck``): backbone pyramid -> :class:`Features`."""

from __future__ import annotations

from collections.abc import Sequence

import torch.nn.functional as nnf
from torch import Tensor, nn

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
