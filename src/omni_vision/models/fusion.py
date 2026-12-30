"""Fusion (registry group ``fusion``): add other modalities to the image dense map."""

from __future__ import annotations

from collections.abc import Mapping

import torch.nn.functional as nnf
from torch import Tensor, nn

from omni_vision.core.registry import register


@register("fusion", "sum")
class SumFusion(nn.Module):
    """``dense + Σ conv1x1_m(x_m)`` over the extra modalities present in the batch.

    ``in_channels`` maps each non-image modality to its encoder's output channels.
    Maps on a different grid are bilinearly resized to the dense map's grid.
    """

    def __init__(self, out_channels: int, in_channels: Mapping[str, int] | None = None) -> None:
        super().__init__()
        self.proj = nn.ModuleDict(
            {m: nn.Conv2d(c, out_channels, 1) for m, c in (in_channels or {}).items()}
        )

    def forward(self, dense: Tensor, extra: Mapping[str, Tensor]) -> Tensor:
        for m, x in extra.items():
            y = self.proj[m](x)
            if y.shape[-2:] != dense.shape[-2:]:
                y = nnf.interpolate(y, size=dense.shape[-2:], mode="bilinear", align_corners=False)
            dense = dense + y
        return dense
