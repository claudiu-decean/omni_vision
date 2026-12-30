from typing import Any

import pytest
import torch
from timm.layers.drop import DropPath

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


@pytest.mark.parametrize("name", ["convnext_atto", "resnet18", "swin_tiny_patch4_window7_224"])
def test_reported_channels_and_strides_match_the_maps(name: str) -> None:  # TC17
    """swin returns channels-last maps, and resnet18 has a fifth stage at stride 2."""
    enc = TimmImageEncoder(model_name=name, pretrained=False).eval()
    with torch.no_grad():
        maps = enc(torch.rand(1, 3, 224, 224))
    assert enc.strides == [4, 8, 16, 32]
    assert [m.shape[1:] for m in maps] == [
        (c, 224 // s, 224 // s) for c, s in zip(enc.channels, enc.strides, strict=True)
    ]


def test_backbone_without_a_pyramid_reports_its_real_strides() -> None:
    enc = TimmImageEncoder(model_name="vit_tiny_patch16_224", pretrained=False)
    assert enc.strides == [16, 16, 16, 16]  # so the contract rejects it


def test_backbone_without_drop_path_support_builds_with_null() -> None:
    enc = TimmImageEncoder(model_name="densenet121", pretrained=False, drop_path_rate=None)
    assert enc.strides == [4, 8, 16, 32]


@pytest.mark.parametrize(
    ("name", "rate", "expected"),
    [
        ("convnext_atto", 0.1, 0.1),
        ("convnext_atto", 0.0, 0.0),
        ("swin_tiny_patch4_window7_224", 0.0, 0.0),  # timm's own default is 0.1
    ],
)
def test_configured_drop_path_rate_is_applied(name: str, rate: float, expected: float) -> None:
    enc = TimmImageEncoder(model_name=name, pretrained=False, drop_path_rate=rate)
    rates = [float(m.drop_prob) for m in enc.modules() if isinstance(m, DropPath)]
    assert max(rates, default=0.0) == pytest.approx(expected)
