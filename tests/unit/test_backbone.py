from typing import Any

import pytest
import torch

from omni_vision.core.registry import build
from omni_vision.models.encoders import TimmImageEncoder


def _no_network(*_: Any, **__: Any) -> Any:
    raise AssertionError("pretrained=False must not download weights")


def test_pretrained_false_does_not_download(monkeypatch: pytest.MonkeyPatch) -> None:  # TC21
    import huggingface_hub
    import timm.models._builder as timm_builder

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(timm_builder, "load_pretrained", _no_network)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _no_network)
    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", _no_network)

    enc = build(
        "modality", {"name": "timm_image", "model_name": "convnext_atto", "pretrained": False}
    )
    assert isinstance(enc, TimmImageEncoder)
    assert enc.modality == "image"


def test_image_encoder_returns_four_stage_pyramid() -> None:
    enc = TimmImageEncoder(model_name="convnext_atto", pretrained=False)
    x = torch.rand(2, 3, 64, 96)
    pyr = enc(x)
    assert len(pyr) == 4 == len(enc.channels)
    for feat, c, s in zip(pyr, enc.channels, (4, 8, 16, 32), strict=True):
        assert feat.shape == (2, c, 64 // s, 96 // s)
    assert enc.out_channels == enc.channels[-1]


def test_image_encoder_normalizes_internally() -> None:
    enc = TimmImageEncoder(model_name="convnext_atto", pretrained=False)
    x = torch.full((1, 3, 1, 1), 0.5)
    expected = (0.5 - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
    torch.testing.assert_close(enc.normalize(x).flatten(), expected)
