"""Matchers (registry group ``matcher``): which query is trained on which labeled box."""

from __future__ import annotations

import torch
import torch.nn.functional as nnf
from scipy.optimize import linear_sum_assignment
from torch import Tensor

from omni_vision.core.errors import ConfigError
from omni_vision.core.registry import register

VELOCITY = 8  # encoded boxes from here on; it is often unknown (NaN), so it is not compared
ALPHA, GAMMA = 0.25, 2.0  # of the focal loss


@register("matcher", "hungarian_3d")
class HungarianMatcher:
    """One query per box, with the lowest total of the focal class cost and the L1 box cost."""

    def __init__(self, class_weight: float = 2.0, box_weight: float = 0.25) -> None:
        for name, value in (("class_weight", class_weight), ("box_weight", box_weight)):
            if value < 0:  # it would look for the worst match
                raise ConfigError(f"matcher.{name} must not be negative, got {value}")
        self.class_weight, self.box_weight = class_weight, box_weight

    def cost(self, scores: Tensor, boxes: Tensor, labels: Tensor, truth: Tensor) -> Tensor:
        """``[Q, G]`` from logits ``[Q, classes]``, labels ``[G]`` and encoded boxes ``[., 10]``."""
        scores = scores.float()[:, labels]
        p = scores.sigmoid()
        found = -ALPHA * (1 - p) ** GAMMA * nnf.logsigmoid(scores)
        missed = -(1 - ALPHA) * p**GAMMA * nnf.logsigmoid(-scores)
        distance = torch.cdist(boxes.float()[:, :VELOCITY], truth.float()[:, :VELOCITY], p=1)
        return self.class_weight * (found - missed) + self.box_weight * distance

    @torch.no_grad()
    def __call__(
        self, scores: Tensor, boxes: Tensor, labels: Tensor, truth: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Indices of the matched queries and of their boxes, for one sample."""
        cost = self.cost(scores, boxes, labels, truth).cpu()
        if not cost.isfinite().all():
            raise ValueError("cannot match boxes: the predictions or the labels are not finite")
        queries, objects = linear_sum_assignment(cost.numpy())
        return (
            torch.as_tensor(queries, dtype=torch.long, device=scores.device),
            torch.as_tensor(objects, dtype=torch.long, device=scores.device),
        )
