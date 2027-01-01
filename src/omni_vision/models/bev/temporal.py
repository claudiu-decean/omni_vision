"""Fuse the BEV map with those of earlier frames (registry group ``temporal``)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as nnf
from torch import Tensor, nn

from omni_vision.core.contracts import check_positive
from omni_vision.core.registry import register
from omni_vision.models.bev.sampling import cell_centers, limit


def warp_bev(
    history: Tensor, ego_motion: Tensor, pc_range: Sequence[float]
) -> tuple[Tensor, Tensor]:
    """Move BEV maps ``[M, C, Hb, Wb]`` of earlier frames to where the car is now.

    ``ego_motion`` ``[M, 4, 4]`` maps the current ego frame to the one of each map. Cells are taken
    to be on the ground at the origin (z = 0). Also returns which cells ``[M, 1, Hb, Wb]`` the
    earlier map covers; the others have no meaning.
    """
    rows, columns = history.shape[-2:]
    with torch.autocast(history.device.type, enabled=False):
        cells = cell_centers((rows, columns), pc_range, 1)[:, :, 0, :2].to(history.device)
        rotation, translation = ego_motion[:, :2, :2].float(), ego_motion[:, :2, 3].float()
        then = cells.flatten(0, 1) @ rotation.transpose(1, 2) + translation[:, None]  # [M, P, 2]
        low = then.new_tensor([pc_range[0], pc_range[1]])
        high = then.new_tensor([pc_range[3], pc_range[4]])
        grid = (then - low) / (high - low) * 2 - 1
        covered = (grid.abs() <= 1).all(-1)
        # Up to the outer cell centers: beyond them, grid_sample blends the map with zeros.
        edge = 1 - 1 / then.new_tensor([columns, rows])
        grid = limit(grid, edge).view(-1, rows, columns, 2)
        warped = nnf.grid_sample(history.float(), grid, align_corners=False)
    return warped, covered.view(-1, 1, rows, columns)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(1, channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(1, channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        return nnf.relu(x + self.body(x))


@register("temporal", "warp_concat")
class WarpConcatFusion(nn.Module):
    """As in BEVFormer v2: align the earlier maps, concatenate all, and mix with residual blocks.

    Where an earlier map has nothing to say, because the scene had not started or the cell was out
    of its range, the current map takes its place.
    """

    def __init__(
        self,
        in_channels: int,
        pc_range: Sequence[float],
        history: Sequence[int],
        num_blocks: int = 2,
    ) -> None:
        super().__init__()
        check_positive("model.temporal", num_blocks=num_blocks)
        self.out_channels = in_channels
        self.pc_range = tuple(pc_range)
        self.reduce = nn.Conv2d((1 + len(history)) * in_channels, in_channels, 1)
        self.blocks = nn.Sequential(*(ResidualBlock(in_channels) for _ in range(num_blocks)))

    def forward(self, bev: Tensor, history: Tensor, ego_motion: Tensor, valid: Tensor) -> Tensor:
        """``bev`` ``[B, C, Hb, Wb]``, ``history`` ``[B, K, C, Hb, Wb]`` with the oldest first,
        ``ego_motion`` ``[B, K, 4, 4]`` and ``valid`` ``[B, K]``."""
        warped, covered = warp_bev(history.flatten(0, 1), ego_motion.flatten(0, 1), self.pc_range)
        usable = covered & valid.flatten()[:, None, None, None]
        current = bev.unsqueeze(1).expand_as(history).flatten(0, 1)
        aligned = torch.where(usable, warped.to(bev.dtype), current)
        out: Tensor = self.blocks(
            self.reduce(torch.cat([bev, aligned.view_as(history).flatten(1, 2)], dim=1))
        )
        return out
