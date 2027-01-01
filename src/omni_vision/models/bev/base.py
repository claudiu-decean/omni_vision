"""The contract of a BEV encoder."""

from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor, nn

from omni_vision.core.contracts import BEV_ENCODER, check_contract
from omni_vision.core.types import ViewGeometry


class BevEncoder(nn.Module):
    """Built with ``in_channels`` and ``level_strides`` of the neck; subclassing is optional.

    ``bev_size`` is ``(Hb, Wb)``: rows run along ego y and columns along ego x, both upwards.
    ``pc_range`` is ``(x0, y0, z0, x1, y1, z1)`` in meters.
    """

    # True: no size in forward depends on the data, which CoreML needs. Export turns it on.
    static_shapes: bool = False

    def __init__(
        self, out_channels: int, bev_size: Sequence[int], pc_range: Sequence[float]
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.bev_size, self.pc_range = bev_size, pc_range
        # Before a subclass uses them.
        check_contract(self, BEV_ENCODER, path="model.bev_encoder", name=type(self).__name__)
        self.bev_size, self.pc_range = tuple(bev_size), tuple(map(float, pc_range))

    def forward(self, levels: list[Tensor], views: ViewGeometry) -> Tensor:
        """``levels`` are ``[B*N, C, h, w]``; returns ``[B, out_channels, Hb, Wb]``.

        Divide pixels by ``stride * (w, h)`` of a level to sample it, not by the image size: a
        level whose stride does not divide the image size covers more than the image.
        """
        raise NotImplementedError
