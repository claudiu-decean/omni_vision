"""Loss functions and multi-task loss weighting."""

from __future__ import annotations

import torch.nn.functional as nnf
from torch import Tensor


def cosine_distance(student: Tensor, teacher: Tensor, dim: int = -1) -> Tensor:
    """Mean of ``1 - cos`` along ``dim``, averaged over every other position."""
    return (1.0 - nnf.cosine_similarity(student, teacher, dim=dim)).mean()


def smooth_l1(student: Tensor, teacher: Tensor, beta: float = 1.0) -> Tensor:
    """Element-wise smooth L1 (Huber with ``beta``), averaged."""
    return nnf.smooth_l1_loss(student, teacher, beta=beta)


__all__ = ["cosine_distance", "smooth_l1"]
