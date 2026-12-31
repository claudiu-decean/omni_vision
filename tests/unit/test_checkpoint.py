from pathlib import Path
from typing import Any

import pytest
import torch

from omni_vision.config import compose
from omni_vision.core.errors import ConfigError
from omni_vision.training import module as module_mod
from omni_vision.training.checkpoint import build_student, load_student


def test_ckpt_loads_with_weights_only(tiny_ckpt: Path) -> None:  # TC41
    ckpt = torch.load(tiny_ckpt, map_location="cpu", weights_only=True)
    assert ckpt["teacher_dims"] == {"dinov3": 32, "siglip2": 32}
    assert not any(k.startswith("teachers.") for k in ckpt["state_dict"])


def test_load_student_builds_no_teacher_and_downloads_nothing(  # TC62
    tiny_ckpt: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = torch.load(tiny_ckpt, map_location="cpu", weights_only=True)
    # As if trained from the default config: gated teachers and a pretrained backbone.
    ckpt["hyper_parameters"]["teachers"] = {"dinov3": {"name": "not-registered"}}
    ckpt["hyper_parameters"]["model"]["encoders"]["image"]["pretrained"] = True
    torch.save(ckpt, tiny_ckpt)

    def no_download(*_: Any, **__: Any) -> None:
        raise AssertionError("the student loader must not download weights")

    monkeypatch.setattr("timm.models._builder.load_pretrained", no_download)
    monkeypatch.setattr(module_mod, "build_teachers", no_download)
    student = load_student(tiny_ckpt)
    assert student.teacher_dims == {"dinov3": 32, "siglip2": 32}
    assert not student.model.training
    for k, v in student.model.state_dict().items():
        torch.testing.assert_close(v, ckpt["state_dict"][f"model.{k}"])
    out = student.model({"image": torch.rand(1, 3, 64, 128)})
    assert set(out) == {"distill_dinov3", "distill_siglip2"}


def test_build_student_leaves_the_config_alone(tiny_ckpt: Path) -> None:
    cfg = torch.load(tiny_ckpt, map_location="cpu", weights_only=True)["hyper_parameters"]
    cfg["model"]["encoders"]["image"]["pretrained"] = True
    build_student(cfg, {"dinov3": 32, "siglip2": 32})
    assert cfg["model"]["encoders"]["image"]["pretrained"] is True


def test_load_student_rejects_other_files(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"missing\.ckpt"):
        load_student(tmp_path / "missing.ckpt")
    torch.save({"state_dict": {}}, tmp_path / "other.ckpt")
    with pytest.raises(ConfigError, match="teacher_dims"):
        load_student(tmp_path / "other.ckpt")


def test_export_config_composes() -> None:
    cfg = compose(["ckpt=x.ckpt"], config_name="export")
    assert (cfg.format, cfg.precision) == ("onnx", "fp16")
