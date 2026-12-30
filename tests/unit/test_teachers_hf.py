"""Hugging Face teachers, tested with tiny random models saved to disk (no network)."""

from pathlib import Path
from typing import Any

import httpx2
import pytest
import torch
from huggingface_hub.errors import GatedRepoError, LocalEntryNotFoundError
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    DINOv3ViTConfig,
    DINOv3ViTModel,
    PreTrainedTokenizerFast,
    SiglipConfig,
    SiglipModel,
)

from omni_vision.components import build
from omni_vision.core.errors import TeacherAccessError
from omni_vision.teachers.base import Teacher
from omni_vision.teachers.hf import load_hf

SMALL: dict[str, Any] = {
    "hidden_size": 32,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "intermediate_size": 64,
}


@pytest.fixture(scope="module")
def dino_dir(tmp_path_factory: pytest.TempPathFactory) -> str:
    path = tmp_path_factory.mktemp("dinov3")
    torch.manual_seed(0)
    DINOv3ViTModel(DINOv3ViTConfig(**SMALL, patch_size=16, num_register_tokens=4)).save_pretrained(
        path
    )
    return str(path)


@pytest.fixture(scope="module")
def siglip_dir(tmp_path_factory: pytest.TempPathFactory) -> str:
    path = tmp_path_factory.mktemp("siglip2")
    vocab = {"<pad>": 0, "<unk>": 1, "night": 2, "day": 3}
    text = {
        **SMALL,
        "vocab_size": 8,
        "projection_size": 32,
        "max_position_embeddings": 64,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 1,
    }
    vision = {**SMALL, "image_size": 64, "patch_size": 16}
    torch.manual_seed(0)
    SiglipModel(SiglipConfig(vision_config=vision, text_config=text)).save_pretrained(path)
    tok = Tokenizer(WordLevel(vocab, unk_token="<unk>"))  # noqa: S106 - vocabulary entry
    tok.pre_tokenizer = Whitespace()
    fast: Any = PreTrainedTokenizerFast  # untyped in transformers
    fast(
        tokenizer_object=tok,
        unk_token="<unk>",  # noqa: S106 - vocabulary entry
        pad_token="<pad>",  # noqa: S106 - vocabulary entry
    ).save_pretrained(path)
    return str(path)


def _build(name: str, path: str, **kw: Any) -> Any:
    return build("teacher", {"name": name, "model_id": path, "revision": "main", **kw})


def _assert_frozen(t: Teacher) -> None:  # TC15 for the real teacher classes
    t.train()
    assert all(not m.training for m in t.modules())
    assert all(not p.requires_grad for p in t.parameters())


def test_dinov3_drops_cls_and_register_tokens(dino_dir: str) -> None:
    t = _build("dinov3", dino_dir)
    image = torch.rand(2, 3, 64, 128)
    out = t(image)
    assert (t.embed_dim, t.patch_size) == (32, 16)
    assert out["summary"].shape == (2, 32)
    assert out["dense"].shape == (2, 32, 4, 8)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    tokens = t.model(pixel_values=(image - mean) / std).last_hidden_state
    torch.testing.assert_close(out["summary"], tokens[:, 0])
    torch.testing.assert_close(out["dense"][:, :, 0, 1], tokens[:, 5 + 1])  # row-major grid
    torch.testing.assert_close(out["dense"][:, :, 1, 0], tokens[:, 5 + 8])
    _assert_frozen(t)


def test_siglip2_interpolates_positions_for_wide_input(siglip_dir: str) -> None:
    t = _build("siglip2", siglip_dir)
    image = torch.rand(2, 3, 256, 448)  # the model was built for 64x64
    out = t(image)
    assert (t.embed_dim, t.patch_size) == (32, 16)
    assert out["summary"].shape == (2, 32)
    assert out["dense"].shape == (2, 32, 16, 28)
    ref = t.vision(pixel_values=(image - 0.5) / 0.5, interpolate_pos_encoding=True)
    torch.testing.assert_close(out["summary"], ref.pooler_output)
    torch.testing.assert_close(out["dense"][:, :, 1, 0], ref.last_hidden_state[:, 28])
    _assert_frozen(t)


def test_siglip2_text_tower_is_opt_in(siglip_dir: str) -> None:
    vision_only = _build("siglip2", siglip_dir)
    assert not any("text" in n for n, _ in vision_only.named_parameters())
    with pytest.raises(RuntimeError, match="load_text"):
        vision_only.encode_text(["night"])


def test_siglip2_encode_text_lowercases_prompts(siglip_dir: str) -> None:
    t = _build("siglip2", siglip_dir, load_text=True)
    out = t.encode_text(["Night", "night", "day"])
    assert out.shape == (3, 32)
    assert not out.requires_grad
    torch.testing.assert_close(out[0], out[1])
    assert not torch.allclose(out[0], out[2])
    _assert_frozen(t)
    image = torch.rand(1, 3, 64, 64)
    torch.testing.assert_close(t(image)["summary"], _build("siglip2", siglip_dir)(image)["summary"])


class _Fails:
    """Stands in for a transformers class; raises like ``from_pretrained`` does."""

    cause: Exception

    @classmethod
    def from_pretrained(cls, *_: Any, **kw: Any) -> None:
        assert kw["trust_remote_code"] is False
        raise OSError("transformers wrapper message") from cls.cause


def _gated() -> GatedRepoError:
    request = httpx2.Request("GET", "https://huggingface.co/org/model")
    return GatedRepoError("401", response=httpx2.Response(401, request=request))


@pytest.mark.parametrize("cause", [_gated(), LocalEntryNotFoundError("offline")])
def test_gated_repo_without_token_raises_actionable_error(cause: Exception) -> None:  # TC54
    failing = type("Failing", (_Fails,), {"cause": cause})
    with pytest.raises(TeacherAccessError) as err:
        load_hf(failing, "org/model", "main")
    msg = str(err.value)
    assert "org/model" in msg
    assert "https://huggingface.co/org/model" in msg
    assert "export HF_TOKEN=" in msg


def test_unrelated_load_errors_are_not_relabelled(tmp_path: Path) -> None:
    with pytest.raises(OSError, match=r"model\.safetensors") as err:
        load_hf(DINOv3ViTModel, str(tmp_path), "main")
    assert not isinstance(err.value, TeacherAccessError)
