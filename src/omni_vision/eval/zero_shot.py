"""Zero-shot classification: image embeddings against text prompts (AC2.4, AC7.2)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as nnf
from torch import Tensor

from omni_vision.teachers.base import TextTeacher


@dataclass(frozen=True)
class Prediction:
    label: str
    score: float  # softmax over the set's labels


class ZeroShot:
    """One prompt set: ``labels`` maps each label to its prompts, whose embeddings are averaged."""

    def __init__(self, teacher: TextTeacher, labels: Mapping[str, Sequence[str]]) -> None:
        self.labels, self.scale = list(labels), teacher.logit_scale
        rows = [
            nnf.normalize(teacher.encode_text(list(prompts)), dim=-1).mean(dim=0)
            for prompts in labels.values()
        ]
        self.text = nnf.normalize(torch.stack(rows), dim=-1)

    @torch.no_grad()
    def __call__(self, embeddings: Tensor) -> list[Prediction]:
        """``embeddings``: ``[B, D]`` in the teacher's image space, from teacher or student."""
        cos = nnf.normalize(embeddings.float(), dim=-1) @ self.text.to(embeddings.device).T
        score, index = (self.scale * cos).softmax(dim=-1).max(dim=-1)
        pairs = zip(index.tolist(), score.tolist(), strict=True)
        return [Prediction(self.labels[i], s) for i, s in pairs]


def summarize(student: Sequence[Prediction], teacher: Sequence[Prediction]) -> dict[str, Any]:
    """Top-1 agreement, with the teacher's label counts: agreement means little if they are
    all the same label."""
    same = sum(s.label == t.label for s, t in zip(student, teacher, strict=True))
    return {
        "top1_agreement": same / len(teacher),
        "teacher_labels": dict(Counter(t.label for t in teacher)),
        "student_labels": dict(Counter(s.label for s in student)),
    }
