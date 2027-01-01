"""``bevformer_v2``: BEV queries that gather camera features with deformable attention.

Follows BEVFormer (arXiv 2203.17270) and v2 (arXiv 2211.10439). The BEV attends only to itself; past
frames are fused outside of the encoder, as in v2.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from omni_vision.core.contracts import check_positive
from omni_vision.core.errors import ConfigError
from omni_vision.core.geometry import project
from omni_vision.core.registry import register
from omni_vision.core.types import ViewGeometry
from omni_vision.models.bev.base import BevEncoder
from omni_vision.models.bev.deformable import DeformableAttention
from omni_vision.models.bev.sampling import cell_centers, is_seen


@dataclass
class SeenQueries:
    """The BEV cells that each camera sees, padded to those of the busiest camera, ``L``.

    A camera sees only a part of the BEV, so this saves most of the memory of the attention.
    """

    index: Tensor  # [B*N, L]: cells, row by row
    pixels: Tensor  # [B*N, L, heights, 2]
    seen: Tensor  # [B*N, L, heights]; all false in the padding
    cameras: int  # N

    @classmethod
    def find(cls, points: Tensor, views: ViewGeometry, all_cells: bool = False) -> SeenQueries:
        """``points`` are ``[Hb, Wb, heights, 3]``.

        With ``all_cells``, each camera keeps every cell in order, so no size depends on the data.
        The result of the attention is the same, and it costs more.
        """
        heights = points.shape[2]
        pixels, depth = project(points.flatten(0, 2), views.ego2img)
        seen = is_seen(pixels, depth, views.image_size)
        b, n = seen.shape[:2]
        pixels, seen = pixels.view(b * n, -1, heights, 2), seen.view(b * n, -1, heights)
        if all_cells:
            index = torch.arange(pixels.shape[1], device=pixels.device).expand(b * n, -1)
            return cls(index, pixels, seen, n)
        hit = seen.any(-1)
        # Unlike int() and a stable sort, these can be exported (ADR-0007).
        length = torch.sym_max(1, hit.sum(1).max().item())
        # Seen cells first, then by number. No two keys are equal, so any sort gives this order.
        cells = hit.shape[1]
        key = hit.int() * cells - torch.arange(cells, device=hit.device, dtype=torch.int32)
        index = key.argsort(dim=1, descending=True)[:, :length]
        rows = torch.arange(b * n, device=index.device)[:, None]
        return cls(index, pixels[rows, index], seen[rows, index], n)


class CameraAttention(nn.Module):
    """Each cell looks at the pixels of its pillar, averaged over the cameras that see it."""

    def __init__(
        self, dims: int, num_levels: int, num_heights: int, num_heads: int, num_points: int
    ) -> None:
        super().__init__()
        self.attention = DeformableAttention(dims, num_levels, num_heights, num_heads, num_points)

    def forward(
        self, query: Tensor, levels: Sequence[Tensor], strides: Sequence[int], cells: SeenQueries
    ) -> Tensor:
        b, q, dims = query.shape
        n, length = cells.cameras, cells.index.shape[1]
        index = cells.index.reshape(b, n * length)
        wide = index.unsqueeze(-1).expand(-1, -1, dims)
        packed = query.gather(1, wide).view(b * n, length, dims)
        out = self.attention(packed, cells.pixels, levels, strides, cells.seen)
        hit = cells.seen.any(-1).view(b, n * length, 1).to(out.dtype)  # without the padding
        total: Tensor = out.new_zeros(b, q, dims).scatter_add(
            1, wide, out.view(b, n * length, dims) * hit
        )
        count = out.new_zeros(b, q, 1).scatter_add(1, index.unsqueeze(-1), hit)
        mean: Tensor = total / count.clamp(min=1)
        return mean


class BevFormerLayer(nn.Module):
    """Attention between cells, attention to the cameras, and a feed-forward network."""

    def __init__(self, dims: int, cameras: CameraAttention, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.between_cells = DeformableAttention(dims, num_heads=num_heads)
        self.cameras = cameras
        self.feed_forward = nn.Sequential(
            nn.Linear(dims, 2 * dims), nn.ReLU(), nn.Dropout(dropout), nn.Linear(2 * dims, dims)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(dims) for _ in range(3))
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        bev: Tensor,
        position: Tensor,
        grid: Tensor,
        levels: Sequence[Tensor],
        strides: Sequence[int],
        cells: SeenQueries,
    ) -> Tensor:
        b, q, dims = bev.shape
        rows, columns = grid.shape[:2]
        bev_map = bev.transpose(1, 2).reshape(b, dims, rows, columns)
        reference = grid.view(1, q, 1, 2).expand(b, -1, -1, -1)
        near = self.between_cells(bev + position, reference, [bev_map], [1])
        bev = self.norms[0](bev + self.dropout(near))
        bev = self.norms[1](
            bev + self.dropout(self.cameras(bev + position, levels, strides, cells))
        )
        out: Tensor = self.norms[2](bev + self.dropout(self.feed_forward(bev)))
        return out


@register("bev_encoder", "bevformer_v2")
class BevFormerEncoder(BevEncoder):
    """``num_points`` is per head, level and height, so 4 heights look at 8 points per level.

    ``camera_embedding`` adds a learned vector to the features of each camera. The model then needs
    ``num_cameras`` cameras, always in the order of training. Without it, any cameras will do.

    ``recompute_layers`` runs each layer again in the backward pass instead of keeping its
    activations. The result is the same; training needs less memory and more time.
    """

    points: Tensor
    grid: Tensor

    def __init__(
        self,
        in_channels: int,
        level_strides: Sequence[int],
        out_channels: int = 256,
        bev_size: Sequence[int] = (50, 50),
        pc_range: Sequence[float] = (-51.2, -51.2, -3.0, 51.2, 51.2, 5.0),
        num_layers: int = 3,
        num_heads: int = 8,
        num_heights: int = 4,
        num_points: int = 2,
        dropout: float = 0.1,
        camera_embedding: bool = True,
        num_cameras: int = 6,
        recompute_layers: bool = False,
    ) -> None:
        super().__init__(out_channels, bev_size, pc_range)
        check_positive(
            "model.bev_encoder",
            num_layers=num_layers,
            num_heights=num_heights,
            num_cameras=num_cameras,
            num_heads=num_heads,
            num_points=num_points,
        )
        switches = {"camera_embedding": camera_embedding, "recompute_layers": recompute_layers}
        for key, value in switches.items():
            if not isinstance(value, bool):  # the text "false" would turn it on
                raise ConfigError(f"model.bev_encoder.{key} must be true or false, got {value!r}")
        if out_channels % 2:
            raise ConfigError(f"model.bev_encoder.out_channels must be even, got {out_channels}")
        self.recompute_layers = recompute_layers
        rows, columns = self.bev_size
        self.level_strides = tuple(level_strides)
        same = in_channels == out_channels
        self.project = nn.Identity() if same else nn.Conv2d(in_channels, out_channels, 1)
        self.level_embedding = nn.Parameter(torch.randn(len(self.level_strides), out_channels))
        self.camera_embedding = (
            nn.Parameter(torch.randn(num_cameras, out_channels)) if camera_embedding else None
        )
        self.queries = nn.Parameter(torch.randn(rows * columns, out_channels))
        self.rows = nn.Parameter(torch.rand(rows, 1, out_channels // 2))
        self.columns = nn.Parameter(torch.rand(1, columns, out_channels // 2))
        self.layers = nn.ModuleList(
            BevFormerLayer(
                out_channels,
                CameraAttention(
                    out_channels, len(self.level_strides), num_heights, num_heads, num_points
                ),
                num_heads,
                dropout,
            )
            for _ in range(num_layers)
        )
        centers = cell_centers(self.bev_size, self.pc_range, num_heights)
        self.register_buffer("points", centers, persistent=False)
        row, column = torch.meshgrid(torch.arange(rows), torch.arange(columns), indexing="ij")
        grid = torch.stack([column, row], dim=-1).float()  # [Hb, Wb, 2] as (x, y)
        self.register_buffer("grid", grid, persistent=False)

    def forward(self, levels: list[Tensor], views: ViewGeometry) -> Tensor:
        b, n = views.ego2img.shape[:2]
        rows, columns = self.bev_size
        cells = SeenQueries.find(self.points, views, all_cells=self.static_shapes)
        maps = [
            self.project(level) + embedding[:, None, None]
            for level, embedding in zip(levels, self.level_embedding, strict=True)
        ]
        if self.camera_embedding is not None:
            if n != len(self.camera_embedding):
                raise ValueError(
                    f"model.bev_encoder.num_cameras is {len(self.camera_embedding)}, got {n} "
                    "cameras; set it to that, or camera_embedding=false for any number"
                )
            cameras = self.camera_embedding.repeat(b, 1)[:, :, None, None]  # [B*N, C, 1, 1]
            maps = [m + cameras for m in maps]
        position = torch.cat(
            [self.rows.expand(-1, columns, -1), self.columns.expand(rows, -1, -1)], dim=-1
        ).flatten(0, 1)
        bev = self.queries.expand(b, -1, -1)
        for layer in self.layers:
            inputs = (bev, position, self.grid, maps, self.level_strides, cells)
            if self.recompute_layers:
                bev = checkpoint(layer, *inputs, use_reentrant=False)
            else:
                bev = layer(*inputs)
        return bev.transpose(1, 2).reshape(b, self.out_channels, rows, columns)
