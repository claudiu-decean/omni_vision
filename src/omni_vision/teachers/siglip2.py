"""``siglip2``: Google's SigLIP2 (fixed-resolution) through ``transformers``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from omni_vision.core.registry import register
from omni_vision.core.types import TeacherOutput
from omni_vision.teachers.base import Teacher
from omni_vision.teachers.hf import load_hf, normalize, to_grid

HALF = (0.5, 0.5, 0.5)
MAX_TEXT_TOKENS = 64  # SigLIP2 was trained on lower-cased text padded to 64 tokens


@register("teacher", "siglip2")
class SigLIP2Teacher(Teacher):
    """Summary is the pooled image embedding, which is aligned with text; dense is the patch grid.

    ``load_text`` also loads the text tower for zero-shot use. Training does not need it, so it
    is off by default to save memory.
    """

    name = "siglip2"

    def __init__(self, model_id: str, revision: str, load_text: bool = False) -> None:
        super().__init__()
        from transformers import AutoTokenizer, SiglipModel, SiglipVisionModel  # slow import

        self.text: Any = None
        self.tokenizer: Any = None
        self.logit_scale = 1.0  # the model's own temperature, read with the text tower
        if load_text:
            full = load_hf(SiglipModel, model_id, revision, dtype=torch.float32)
            self.vision, self.text = full.vision_model, full.text_model
            self.logit_scale = float(full.logit_scale.detach().exp())
            self.tokenizer = load_hf(AutoTokenizer, model_id, revision)
        else:
            self.vision = load_hf(SiglipVisionModel, model_id, revision, dtype=torch.float32)
        cfg = self.vision.config
        self.embed_dim, self.patch_size = int(cfg.hidden_size), int(cfg.patch_size)
        self.freeze()

    def forward(self, image01: Tensor) -> TeacherOutput:
        out = self.vision(
            pixel_values=normalize(image01, HALF, HALF), interpolate_pos_encoding=True
        )
        return {
            "summary": out.pooler_output,
            "dense": to_grid(out.last_hidden_state, image01, self.patch_size),
        }

    @torch.no_grad()
    def encode_text(self, prompts: Sequence[str]) -> Tensor:
        """Text embeddings ``[P, D]`` (not normalized) in the same space as ``summary``."""
        if self.text is None:
            raise RuntimeError(
                "the SigLIP2 text tower is not loaded; set teachers.<name>.load_text=true"
            )
        ids = self.tokenizer(
            [p.lower() for p in prompts],
            padding="max_length",
            max_length=MAX_TEXT_TOKENS,
            truncation=True,
            return_tensors="pt",
        )["input_ids"]
        device = next(self.text.parameters()).device
        out: Tensor = self.text(input_ids=ids.to(device)).pooler_output
        return out
