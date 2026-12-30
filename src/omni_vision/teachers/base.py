"""Teacher interface and the provider that supplies distillation targets per batch."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, Protocol, Self, runtime_checkable

import torch
from torch import Tensor, nn

from omni_vision.core.types import IMAGE, Batch, TeacherOutput, teacher_key


class Teacher(nn.Module):
    """A frozen feature extractor: ``forward(image01) -> {"summary": [B,D], "dense": [B,D,h,w]}``.

    Subclasses call :meth:`freeze` at the end of ``__init__``. ``train()`` always keeps the
    teacher in eval mode, so dropout and norm statistics never change (AC3.1).
    """

    name: str
    embed_dim: int
    patch_size: int

    def freeze(self) -> None:
        self.requires_grad_(False)
        self.train(False)

    def train(self, mode: bool = True) -> Self:
        return super().train(False)

    def forward(self, image01: Tensor) -> TeacherOutput:
        raise NotImplementedError


@runtime_checkable
class TextTeacher(Protocol):
    """A teacher whose image summaries live in the same space as text (zero-shot)."""

    logit_scale: float

    def encode_text(self, prompts: Sequence[str]) -> Tensor:
        """``[P, D]`` text embeddings."""
        raise NotImplementedError


class TeacherProvider:
    """``online``: run the frozen teachers on the batch image. ``offline``: read the
    precomputed ``teacher/<name>/{summary,dense}`` entries from the batch; only the names in
    ``teachers`` are used."""

    def __init__(
        self,
        teachers: Mapping[str, Any] | nn.ModuleDict,
        mode: Literal["online", "offline"] = "online",
    ) -> None:
        if mode not in ("online", "offline"):
            raise ValueError(f"teacher_provider.mode must be 'online' or 'offline', got {mode!r}")
        self.teachers, self.mode = teachers, mode

    def __call__(self, batch: Batch) -> dict[str, TeacherOutput]:
        if self.mode == "offline":
            return {name: self._from_batch(batch, name) for name in self.teachers}
        with torch.no_grad():
            return {name: t(batch[IMAGE]) for name, t in self.teachers.items()}

    @staticmethod
    def _from_batch(batch: Batch, name: str) -> TeacherOutput:
        out = {}
        for kind in ("summary", "dense"):
            key = teacher_key(name, kind)
            if key not in batch:
                raise KeyError(f"offline teacher target '{key}' is not in the batch")
            out[kind] = batch[key]
        return out
