"""TC55: the pinned Hugging Face teachers load and return the documented shapes.

Run with ``uv run --extra cpu pytest -m network --no-cov``. DINOv3 is gated and needs HF_TOKEN.
"""

from typing import Any

import pytest
import torch
from omegaconf import OmegaConf

from omni_vision.components import build
from omni_vision.config import compose
from omni_vision.core.errors import TeacherAccessError

pytestmark = [pytest.mark.integration, pytest.mark.network]


def _load_or_skip(name: str) -> Any:
    cfg: Any = OmegaConf.to_container(compose().teachers[name], resolve=True)
    try:
        return build("teacher", cfg)
    except TeacherAccessError as e:
        return pytest.skip(str(e))


@pytest.mark.parametrize("name", ["dinov3", "siglip2"])
def test_real_teachers_load_and_output_shapes(name: str) -> None:
    teacher = _load_or_skip(name)
    out = teacher(torch.rand(1, 3, 256, 448))
    assert out["summary"].shape == (1, 768)
    assert out["dense"].shape == (1, 768, 16, 28)
    assert out["dense"].isfinite().all()


def test_real_siglip2_matches_text_to_text() -> None:
    cfg = OmegaConf.to_container(compose().teachers.siglip2, resolve=True)
    teacher = build("teacher", {**cfg, "load_text": True})  # type: ignore[dict-item]
    emb = torch.nn.functional.normalize(
        teacher.encode_text(["a photo of a car", "a picture of a car", "a bowl of soup"]), dim=-1
    )
    assert emb.shape == (3, 768)
    assert emb[0] @ emb[1] > emb[0] @ emb[2]
