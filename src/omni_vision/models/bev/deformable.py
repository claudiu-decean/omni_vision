"""Deformable attention with ``grid_sample``, so it needs no custom CUDA code (ADR-0005)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import reduce

import torch
import torch.nn.functional as nnf
from torch import Tensor, nn

from omni_vision.core.errors import ConfigError


class DeformableAttention(nn.Module):
    """Each query looks at a few learned points around its reference points.

    Used between a query and the camera maps, between BEV cells (a map with stride 1), and later
    between object queries and the BEV. The caller adds the residual, norm and dropout.
    """

    def __init__(
        self,
        dims: int,
        num_levels: int = 1,
        num_references: int = 1,
        num_heads: int = 8,
        num_points: int = 4,
    ) -> None:
        """``num_points`` is per head, level and reference point."""
        super().__init__()
        counts = {"num_levels": num_levels, "num_references": num_references}
        for name, count in {**counts, "num_heads": num_heads, "num_points": num_points}.items():
            if count < 1:
                raise ConfigError(f"{name} must be at least 1, got {count}")
        if dims % num_heads:
            raise ConfigError(f"{dims} channels cannot be split over num_heads={num_heads}")
        self.shape = (num_heads, num_levels, num_references, num_points)
        self.offsets = nn.Linear(dims, 2 * math.prod(self.shape))
        self.weights = nn.Linear(dims, math.prod(self.shape))
        self.value = nn.Conv2d(dims, dims, 1)
        self.output = nn.Linear(dims, dims)
        self._reset()

    def _reset(self) -> None:
        """Heads start in different directions, points at growing distance, equal weights."""
        heads, _, _, points = self.shape
        angle = torch.arange(heads) * 2 * math.pi / heads
        direction = torch.stack([angle.cos(), angle.sin()], dim=-1)
        direction = direction / direction.abs().amax(-1, keepdim=True)
        steps = torch.arange(1, points + 1)[:, None]
        start = (direction[:, None, None, None] * steps).expand(*self.shape, 2)
        with torch.no_grad():
            self.offsets.bias.copy_(start.flatten())
        for zero in (self.offsets.weight, self.weights.weight, self.weights.bias):
            nn.init.zeros_(zero)
        for layer in (self.value, self.output):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)  # type: ignore[arg-type]

    def forward(
        self,
        query: Tensor,
        reference: Tensor,
        maps: Sequence[Tensor],
        strides: Sequence[int],
        seen: Tensor | None = None,
    ) -> Tensor:
        """Returns ``[B, Q, C]`` for a ``query`` of that shape.

        ``reference`` ``[B, Q, R, 2]`` is in input pixels ``(x, y)`` with centers at integers, and
        ``maps`` are ``[B, C, h, w]``. Offsets are in cells of each map. References that are not
        ``seen`` (``[B, Q, R]``) add nothing, and neither do points outside a map. A query that
        sees nothing still gets the bias of the output layer, so the caller must drop it.
        """
        b, q, dims = query.shape
        heads, levels, refs, points = self.shape
        if len(maps) != levels or reference.shape[2] != refs:
            raise ValueError(
                f"the attention is built for {levels} maps and {refs} reference points, "
                f"got {len(maps)} and {reference.shape[2]}"
            )
        looks = refs * points  # per head and level
        # CoreML allows at most 5 dimensions (ADR-0007).
        offsets = self.offsets(query).view(b, q, heads, levels, 2 * looks)
        # Keep this softmax at 3 dimensions: with 4, CoreML gives wrong values on the CPU.
        weights = self.weights(query).view(b, q * heads, -1).softmax(-1)
        reference = reference.float()
        if seen is not None:
            weights = weights.view(b, q, heads * levels, refs, points) * seen[:, :, None, :, None]
            reference = torch.where(seen.unsqueeze(-1), reference, 0.0)  # it can be inf
        weights = weights.view(b, q, heads, levels, looks)
        reference = reference.unsqueeze(3).expand(-1, -1, -1, points, -1)
        reference = reference.reshape(b, 1, q, looks, 2)  # the same for all heads
        sums = []
        for i, (level, stride) in enumerate(zip(maps, strides, strict=True)):
            h, w = level.shape[-2:]
            value = self.value(level).reshape(b * heads, dims // heads, h, w)
            # Positions stay in float32 under autocast, where the offsets are in half precision.
            cells = (reference + 0.5) / stride  # the map covers 0 to (w, h)
            offset = offsets[:, :, :, i].float().transpose(1, 2).reshape(b, heads, q, looks, 2)
            grid = (cells + offset) / torch.tensor([w, h], device=cells.device) * 2 - 1
            grid = grid.reshape(b * heads, q, looks, 2)
            sampled = nnf.grid_sample(value.float(), grid, align_corners=False)
            sampled = sampled.to(value.dtype)  # it is kept for the backward pass
            weight = weights[:, :, :, i].transpose(1, 2).reshape(b * heads, 1, q, looks)
            sums.append((sampled * weight).sum(-1))
        out = reduce(torch.add, sums)
        result: Tensor = self.output(out.view(b, dims, q).transpose(1, 2).to(query.dtype))
        return result
