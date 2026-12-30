"""Feature distillation from a frozen teacher (``distill_feature``, ADR-0004)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as nnf
from torch import Tensor, nn

from omni_vision.core.registry import register
from omni_vision.core.types import IMAGE, Features, TaskOutput, TeacherOutput
from omni_vision.losses import cosine_distance, smooth_l1
from omni_vision.tasks.base import Task


@register("task", "distill_feature")
class DistillFeatureTask(Task):
    """MLP adaptors map the student's summary and dense features into the teacher's space.

    ``loss = w_sc·(1-cos) + w_sl·smoothL1`` on the summary ``+ w_dc·(1-cos)`` per dense
    location. The student's dense map is bilinearly resized to the teacher's grid when
    they differ (AC3.4).

    ``task_name``, ``dense_channels``, ``summary_channels`` and ``teacher_dim`` are
    injected at build time; the rest comes from ``configs/tasks/*.yaml``.
    """

    def __init__(
        self,
        *,
        task_name: str,
        teacher: str,
        dense_channels: int,
        summary_channels: int,
        teacher_dim: int,
        requires: Sequence[str] = (IMAGE,),
        weight: float = 1.0,
        hidden_dim: int = 1024,
        summary_cos_weight: float = 1.0,
        summary_l1_weight: float = 1.0,
        dense_cos_weight: float = 1.0,
    ) -> None:
        super().__init__(task_name, requires, weight)
        self.teacher = teacher
        self.w_sc, self.w_sl, self.w_dc = summary_cos_weight, summary_l1_weight, dense_cos_weight
        self.summary_adaptor = nn.Sequential(
            nn.Linear(summary_channels, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, teacher_dim)
        )
        self.dense_adaptor = nn.Sequential(
            nn.Conv2d(dense_channels, hidden_dim, 1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, teacher_dim, 1),
        )

    def forward(self, f: Features) -> TaskOutput:
        return {"summary": self.summary_adaptor(f.summary), "dense": self.dense_adaptor(f.dense)}

    @staticmethod
    def _to_teacher_grid(student: Tensor, teacher: Tensor) -> Tensor:
        if student.shape[-2:] == teacher.shape[-2:]:
            return student
        return nnf.interpolate(
            student, size=teacher.shape[-2:], mode="bilinear", align_corners=False
        )

    def loss(self, out: TaskOutput, target: TeacherOutput) -> dict[str, Tensor]:
        missing = sorted({"summary", "dense"} - set(target))
        if missing:
            raise KeyError(f"task '{self.name}': teacher target is missing {missing}")
        t_sum, t_dense = target["summary"].to(out["summary"].dtype), target["dense"]
        dense = self._to_teacher_grid(out["dense"], t_dense)
        parts = {
            "summary_cos": cosine_distance(out["summary"], t_sum),
            "summary_l1": smooth_l1(out["summary"], t_sum),
            "dense_cos": cosine_distance(dense, t_dense.to(dense.dtype), dim=1),
        }
        total = (
            self.w_sc * parts["summary_cos"]
            + self.w_sl * parts["summary_l1"]
            + self.w_dc * parts["dense_cos"]
        )
        return {"loss": total, **parts}

    @torch.no_grad()
    def metrics(self, out: TaskOutput, target: TeacherOutput) -> dict[str, Tensor]:
        dense = self._to_teacher_grid(out["dense"], target["dense"])
        return {
            "summary_cos_sim": nnf.cosine_similarity(
                out["summary"], target["summary"], dim=-1
            ).mean(),
            "dense_cos_sim": nnf.cosine_similarity(dense, target["dense"], dim=1).mean(),
        }
