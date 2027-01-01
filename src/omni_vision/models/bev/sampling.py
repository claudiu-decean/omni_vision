"""Look up camera features at 3D points, shared by the BEV encoders."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as nnf
from torch import Tensor

OUTSIDE = 10.0  # in grid coordinates, where a map covers -1 to 1


def cell_centers(bev_size: Sequence[int], pc_range: Sequence[float], heights: int) -> Tensor:
    """Ego-frame points ``[Hb, Wb, heights, 3]`` in the middle of each cell of the range.

    Rows run along ego y and columns along ego x.
    """
    x, y, z = (
        low + (high - low) * (torch.arange(n) + 0.5) / n
        for low, high, n in zip(
            pc_range[:3], pc_range[3:], (bev_size[1], bev_size[0], heights), strict=True
        )
    )
    rows, columns, levels = torch.meshgrid(y, x, z, indexing="ij")
    return torch.stack([columns, rows, levels], dim=-1)


def is_seen(pixels: Tensor, depth: Tensor, image_size: tuple[int, int]) -> Tensor:
    """Which projected points ``[..., 2]`` are in front of the camera and inside the image."""
    h, w = image_size
    u, v = pixels.unbind(-1)
    return (depth > 0) & (u >= -0.5) & (u < w - 0.5) & (v >= -0.5) & (v < h - 0.5)


def limit(grid: Tensor, edge: Tensor) -> Tensor:
    """``grid.clamp(-edge, edge)``, in a form that CoreML can convert (ADR-0007)."""
    return torch.maximum(torch.minimum(grid, edge), -edge)


def sample_level(level: Tensor, stride: int, pixels: Tensor, seen: Tensor) -> Tensor:
    """Features ``[B, N, C, P]`` of a map ``[B*N, C, h, w]`` at the pixels ``[B, N, P, 2]``.

    Points that are not ``seen`` (``[B, N, P]``) get zeros. Always float32: in half precision,
    a grid coordinate would be off by up to half a pixel.
    """
    b, n = pixels.shape[:2]
    h, w = level.shape[-2:]
    size = torch.tensor([w, h], device=pixels.device, dtype=torch.float32)
    with torch.autocast(pixels.device.type, enabled=False):
        grid = (pixels.float() + 0.5) / (stride * size) * 2 - 1  # the map can exceed the image
        # Up to the outer cell centers: beyond them, grid_sample blends the map with zeros.
        grid = limit(grid, 1 - 1 / size)
        grid = torch.where(seen.unsqueeze(-1), grid, OUTSIDE)
        out: Tensor = nnf.grid_sample(
            level.float(), grid.flatten(0, 1).unsqueeze(2), align_corners=False
        )  # [B*N, C, P, 1]
    return out.reshape(b, n, *out.shape[1:3])
