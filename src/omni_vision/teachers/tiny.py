"""``tiny_vit``: a small random ViT with the teacher interface, for tests and smoke runs."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from omni_vision.core.registry import register
from omni_vision.core.types import TeacherOutput
from omni_vision.teachers.base import Teacher


@register("teacher", "tiny_vit")
class TinyViTTeacher(Teacher):
    """Patch embedding plus one transformer layer, randomly initialized from ``seed``.

    Summary is the mean token; dense is the patch grid ``[B, D, H/16, W/16]``. No download.
    """

    name = "tiny_vit"

    def __init__(self, embed_dim: int = 32, patch_size: int = 16, seed: int = 0) -> None:
        super().__init__()
        self.embed_dim, self.patch_size = embed_dim, patch_size
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.patch = nn.Conv2d(3, embed_dim, patch_size, stride=patch_size)
            self.block = nn.TransformerEncoderLayer(
                embed_dim, nhead=2, dim_feedforward=2 * embed_dim, dropout=0.0, batch_first=True
            )
        self.freeze()

    def forward(self, image01: Tensor) -> TeacherOutput:
        grid = self.patch(image01)
        b, d, h, w = grid.shape
        tokens = self.block(grid.flatten(2).transpose(1, 2))
        dense = tokens.transpose(1, 2).reshape(b, d, h, w)
        return {"summary": tokens.mean(dim=1), "dense": dense}
