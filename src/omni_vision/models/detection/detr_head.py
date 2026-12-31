"""``deformable_detr_3d``: object queries that look at the BEV and refine a 3D box per layer."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn

from omni_vision.core.boxes import ENCODED_DIM
from omni_vision.core.contracts import check_positive
from omni_vision.core.errors import ConfigError
from omni_vision.core.registry import register
from omni_vision.models.bev.deformable import DeformableAttention

PRIOR = 0.01  # score of every class at the start, because most queries find nothing


class DecoderLayer(nn.Module):
    """Attention between queries, attention to the BEV, and a feed-forward network."""

    def __init__(self, dims: int, num_heads: int, num_points: int, dropout: float) -> None:
        super().__init__()
        self.look = DeformableAttention(dims, num_heads=num_heads, num_points=num_points)
        self.between_queries = nn.MultiheadAttention(dims, num_heads, dropout, batch_first=True)
        self.feed_forward = nn.Sequential(
            nn.Linear(dims, 2 * dims), nn.ReLU(), nn.Dropout(dropout), nn.Linear(2 * dims, dims)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(dims) for _ in range(3))
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: Tensor, position: Tensor, reference: Tensor, bev: Tensor) -> Tensor:
        """``reference`` ``[B, Q, 1, 2]`` is in BEV cells ``(column, row)``."""
        asked = query + position
        others = self.between_queries(asked, asked, query, need_weights=False)[0]
        query = self.norms[0](query + self.dropout(others))
        found = self.look(query + position, reference, [bev], [1])
        query = self.norms[1](query + self.dropout(found))
        out: Tensor = self.norms[2](query + self.dropout(self.feed_forward(query)))
        return out


@register("head", "deformable_detr_3d")
class DeformableDetrHead(nn.Module):
    """Every layer gives a prediction, and moves the box center that the next one looks at.

    The box sizes, heading and velocity are predicted anew by each layer.
    """

    low: Tensor
    span: Tensor
    cells: Tensor

    def __init__(
        self,
        in_channels: int,
        bev_size: Sequence[int],
        pc_range: Sequence[float],
        num_classes: int,
        num_queries: int = 300,
        num_layers: int = 6,
        num_heads: int = 8,
        num_points: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        counts = {"num_queries": num_queries, "num_layers": num_layers}
        check_positive("head", **counts, num_heads=num_heads, num_points=num_points)
        if in_channels % num_heads:
            raise ConfigError(
                f"head.num_heads must divide the {in_channels} channels of the BEV, got {num_heads}"
            )
        dims = in_channels
        self.bev_shape = (in_channels, *bev_size)
        self.num_classes = num_classes
        self.queries = nn.Parameter(torch.randn(num_queries, dims))
        self.positions = nn.Parameter(torch.randn(num_queries, dims))
        self.reference = nn.Linear(dims, 3)  # x, y, z in the range, before the sigmoid
        nn.init.xavier_uniform_(self.reference.weight)
        nn.init.zeros_(self.reference.bias)
        self.layers = nn.ModuleList(
            DecoderLayer(dims, num_heads, num_points, dropout) for _ in range(num_layers)
        )
        self.scores = nn.ModuleList(self._classifier(dims, num_classes) for _ in range(num_layers))
        self.boxes = nn.ModuleList(self._regressor(dims) for _ in range(num_layers))
        low, high = torch.tensor(pc_range).view(2, 3)
        self.register_buffer("low", low, persistent=False)
        self.register_buffer("span", high - low, persistent=False)
        cells = torch.tensor([bev_size[1], bev_size[0]]).float()
        self.register_buffer("cells", cells, persistent=False)

    @staticmethod
    def _classifier(dims: int, num_classes: int) -> nn.Module:
        last = nn.Linear(dims, num_classes)
        nn.init.constant_(last.bias, -math.log((1 - PRIOR) / PRIOR))
        hidden = [nn.Linear(dims, dims), nn.LayerNorm(dims), nn.ReLU()]
        return nn.Sequential(*hidden, nn.Linear(dims, dims), nn.LayerNorm(dims), nn.ReLU(), last)

    @staticmethod
    def _regressor(dims: int) -> nn.Module:
        last = nn.Linear(dims, ENCODED_DIM)
        nn.init.zeros_(last.weight)  # start at the reference point
        nn.init.zeros_(last.bias)
        return nn.Sequential(
            nn.Linear(dims, dims), nn.ReLU(), nn.Linear(dims, dims), nn.ReLU(), last
        )

    def forward(self, bev: Tensor) -> dict[str, Tensor]:
        """``logits`` ``[layers, B, Q, classes]`` and encoded ``boxes`` ``[layers, B, Q, 10]``.

        The boxes are float32 also under autocast: float16 has steps of 3 cm at 50 m. What a layer
        predicts is still rounded, which moves a center by a few centimeters.
        """
        if tuple(bev.shape[1:]) != self.bev_shape:
            shape = ", ".join(map(str, self.bev_shape))
            raise ValueError(f"expected a BEV map [B, {shape}], got {list(bev.shape)}")
        b = len(bev)
        query = self.queries.expand(b, -1, -1)
        position = self.positions.expand(b, -1, -1)
        center = self.reference(position).float()  # before the sigmoid
        logits, boxes = [], []
        for layer, score, box in zip(self.layers, self.scores, self.boxes, strict=True):
            where = center[..., :2].sigmoid() * self.cells - 0.5
            query = layer(query, position, where.unsqueeze(2), bev)
            step = box(query)
            center = center + step[..., :3]
            logits.append(score(query))
            boxes.append(torch.cat([self.low + self.span * center.sigmoid(), step[..., 3:]], -1))
            center = center.detach()  # each layer learns only its own step
        return {"logits": torch.stack(logits), "boxes": torch.stack(boxes)}
