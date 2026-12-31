"""``ipm``: a BEV encoder without attention, as a baseline (inverse perspective mapping)."""

from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor, nn

from omni_vision.core.errors import ConfigError
from omni_vision.core.geometry import project
from omni_vision.core.registry import register
from omni_vision.core.types import ViewGeometry
from omni_vision.models.bev.base import BevEncoder
from omni_vision.models.bev.sampling import cell_centers, is_seen, sample_level


@register("bev_encoder", "ipm")
class IpmEncoder(BevEncoder):
    """Averages the image features at ``num_heights`` fixed points above each cell.

    The average is over the cameras that see a point and over the levels. A point that no camera
    sees gets zeros. Two convolutions then combine the heights and the neighboring cells.
    """

    points: Tensor

    def __init__(
        self,
        in_channels: int,
        level_strides: Sequence[int],
        out_channels: int = 256,
        bev_size: Sequence[int] = (100, 100),
        pc_range: Sequence[float] = (-51.2, -51.2, -3.0, 51.2, 51.2, 5.0),
        num_heights: int = 4,
    ) -> None:
        super().__init__(out_channels, bev_size, pc_range)
        if not isinstance(num_heights, int) or num_heights < 1:
            raise ConfigError(
                f"model.bev_encoder.num_heights must be a positive int, got {num_heights!r}"
            )
        self.level_strides = tuple(level_strides)
        centers = cell_centers(self.bev_size, self.pc_range, num_heights)
        self.register_buffer("points", centers, persistent=False)
        self.combine = nn.Sequential(
            nn.Conv2d(in_channels * num_heights, out_channels, 1),
            nn.GroupNorm(1, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
        )

    def lift(self, levels: list[Tensor], views: ViewGeometry) -> Tensor:
        """The averaged features ``[B, heights * C, Hb, Wb]``."""
        rows, columns, heights = self.points.shape[:3]
        pixels, depth = project(self.points.flatten(0, 2), views.ego2img)
        seen = is_seen(pixels, depth, views.image_size)
        total = depth.new_zeros(())
        for level, stride in zip(levels, self.level_strides, strict=True):
            total = total + sample_level(level, stride, pixels, seen).sum(1)  # over the cameras
        mean = total / (len(levels) * seen.sum(1).clamp(min=1).unsqueeze(1))
        return mean.reshape(*mean.shape[:2], rows, columns, heights).movedim(-1, 1).flatten(1, 2)

    def forward(self, levels: list[Tensor], views: ViewGeometry) -> Tensor:
        out: Tensor = self.combine(self.lift(levels, views))
        return out
