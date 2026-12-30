"""Combine per-task losses into one scalar (``model.loss_weighting``)."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor, nn

from omni_vision.core.registry import register


class _Weighting(nn.Module):
    def __init__(self, weights: Mapping[str, float]) -> None:
        super().__init__()
        self.task_names = list(weights)
        self.weights = {k: float(v) for k, v in weights.items()}

    def _check(self, losses: Mapping[str, Tensor]) -> None:
        unknown = sorted(set(losses) - set(self.task_names))
        missing = sorted(set(self.task_names) - set(losses))
        if unknown or missing:
            raise KeyError(f"task losses do not match tasks: unknown={unknown} missing={missing}")

    def effective_weights(self) -> dict[str, float]:
        raise NotImplementedError


@register("loss", "fixed")
class FixedWeighting(_Weighting):
    """Total = Σ weight_t · loss_t."""

    def forward(self, losses: Mapping[str, Tensor]) -> Tensor:
        self._check(losses)
        return torch.stack([self.weights[k] * losses[k] for k in self.task_names]).sum()

    def effective_weights(self) -> dict[str, float]:
        return dict(self.weights)


@register("loss", "uncertainty")
class UncertaintyWeighting(_Weighting):
    """Learned homoscedastic uncertainty (Kendall et al., 2018).

    Total = Σ weight_t · (exp(-s_t) · loss_t + s_t), with one learnable log-variance
    ``s_t`` per task. The effective weight ``weight_t · exp(-s_t)`` is always positive.
    """

    def __init__(self, weights: Mapping[str, float]) -> None:
        super().__init__(weights)
        self.log_vars = nn.Parameter(torch.zeros(len(self.task_names)))

    def forward(self, losses: Mapping[str, Tensor]) -> Tensor:
        self._check(losses)
        terms = [
            self.weights[k] * (torch.exp(-self.log_vars[i]) * losses[k] + self.log_vars[i])
            for i, k in enumerate(self.task_names)
        ]
        return torch.stack(terms).sum()

    def effective_weights(self) -> dict[str, float]:
        precision = torch.exp(-self.log_vars.detach()).tolist()
        return {k: self.weights[k] * p for k, p in zip(self.task_names, precision, strict=True)}
