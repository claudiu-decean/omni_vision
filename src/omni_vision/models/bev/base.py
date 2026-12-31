"""The contract of a BEV encoder."""

from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor, nn

from omni_vision.core.types import ViewGeometry


class BevEncoder(nn.Module):
    """Built with ``in_channels`` and ``level_strides`` of the neck; subclassing is optional.

    ``bev_size`` is ``(Hb, Wb)``: rows run along ego y and columns along ego x, both upwards.
    ``pc_range`` is ``(x0, y0, z0, x1, y1, z1)`` in meters.
    """

    def __init__(
        self, out_channels: int, bev_size: Sequence[int], pc_range: Sequence[float]
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.bev_size = (int(bev_size[0]), int(bev_size[1]))
        self.pc_range = tuple(float(v) for v in pc_range)

    def forward(self, levels: list[Tensor], views: ViewGeometry) -> Tensor:
        """``levels`` are ``[B*N, C, h, w]``; returns ``[B, out_channels, Hb, Wb]``."""
        raise NotImplementedError
