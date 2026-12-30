"""``dinov3``: Meta's DINOv3 ViT through ``transformers`` (gated: needs ``HF_TOKEN``)."""

from __future__ import annotations

import torch
from torch import Tensor

from omni_vision.core.registry import register
from omni_vision.core.types import TeacherOutput
from omni_vision.models.encoders import IMAGENET_MEAN, IMAGENET_STD
from omni_vision.teachers.base import Teacher
from omni_vision.teachers.hf import load_hf, normalize, to_grid


@register("teacher", "dinov3")
class DINOv3Teacher(Teacher):
    """Summary is the CLS token; dense is the patch grid, without the register tokens."""

    name = "dinov3"

    def __init__(self, model_id: str, revision: str) -> None:
        super().__init__()
        from transformers import DINOv3ViTModel  # slow import, only needed when used

        self.model = load_hf(DINOv3ViTModel, model_id, revision, dtype=torch.float32)
        cfg = self.model.config
        self.embed_dim, self.patch_size = int(cfg.hidden_size), int(cfg.patch_size)
        self.n_prefix = 1 + int(cfg.num_register_tokens)
        self.freeze()

    def forward(self, image01: Tensor) -> TeacherOutput:
        x = normalize(image01, IMAGENET_MEAN, IMAGENET_STD)
        tokens = self.model(pixel_values=x).last_hidden_state
        return {
            "summary": tokens[:, 0],
            "dense": to_grid(tokens[:, self.n_prefix :], image01, self.patch_size),
        }
