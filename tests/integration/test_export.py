import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from omni_vision.cli.export import export
from omni_vision.config import CONFIG_DIR, compose
from omni_vision.core.errors import ExportParityError
from omni_vision.export.wrapper import ExportWrapper, Parity, check_parity
from omni_vision.models.omni import build_model
from omni_vision.training.checkpoint import load_student

pytestmark = pytest.mark.integration
EXPERIMENTS = Path(CONFIG_DIR) / "experiment"
NAMES = [f"distill_{t}.{k}" for t in ("dinov3", "siglip2") for k in ("summary", "dense")]


def _cfg(ckpt: Path, out: Path, *extra: str) -> DictConfig:
    return compose([f"ckpt='{ckpt}'", f"out_dir='{out}'", *extra], config_name="export")


def test_onnx_export_opset17_parity_1e3(tiny_ckpt: Path, tmp_path: Path) -> None:  # TC45
    result = export(_cfg(tiny_ckpt, tmp_path / "out"))
    assert result.path == tmp_path / "out" / "omni_vision.onnx"
    proto = onnx.load(result.path)
    assert next(o.version for o in proto.opset_import if o.domain == "") >= 17
    sess = ort.InferenceSession(result.path, providers=["CPUExecutionProvider"])
    assert [i.name for i in sess.get_inputs()] == ["image"]
    assert sess.get_inputs()[0].shape == [1, 3, 64, 128]  # the size it was trained at
    assert [o.name for o in sess.get_outputs()] == NAMES

    x = torch.rand(1, 3, 64, 128, generator=torch.Generator().manual_seed(7))
    out = load_student(tiny_ckpt).model({"image": x})
    want = [out[n.split(".")[0]][n.split(".")[1]].detach().numpy() for n in NAMES]
    for a, b in zip(want, sess.run(None, {"image": x.numpy()}), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-3, rtol=0)


def test_exported_graph_excludes_teachers(tiny_ckpt: Path, tmp_path: Path) -> None:  # TC48
    student = load_student(tiny_ckpt)
    proto = onnx.load(export(_cfg(tiny_ckpt, tmp_path / "out")).path)
    names = [i.name for i in proto.graph.initializer]
    assert names
    assert not [n for n in names if "teacher" in n]
    n_weights = sum(int(np.prod(i.dims)) for i in proto.graph.initializer)
    n_student = sum(p.numel() for p in student.model.parameters())
    assert n_weights <= n_student * 1.01  # only the student, plus a few shape constants


@pytest.mark.skipif(sys.platform != "darwin", reason="CoreML needs macOS")
@pytest.mark.filterwarnings("ignore")  # coremltools emits its own deprecation warnings
@pytest.mark.parametrize("precision", ["fp16", "fp32"])
def test_coreml_export_parity_fp16_relative_and_fp32_absolute(  # TC46
    tiny_ckpt: Path, tmp_path: Path, precision: str
) -> None:
    import coremltools as ct

    cfg = _cfg(tiny_ckpt, tmp_path / "out", "format=coreml", f"precision={precision}")
    result = export(cfg)
    assert result.path.name == "omni_vision.mlpackage"
    assert result.path.is_dir()
    assert list(result.parity) == NAMES
    image = ct.models.MLModel(str(result.path)).get_spec().description.input[0]
    float32 = ct.proto.FeatureTypes_pb2.ArrayFeatureType.FLOAT32
    assert image.type.multiArrayType.dataType == float32  # apps fill this buffer
    for p in result.parity.values():
        assert p.relative <= 0.02 if precision == "fp16" else p.absolute <= 1e-2


def test_parity_failure_names_output_and_error() -> None:
    a = {"t.summary": np.array([1.0, -10.0])}
    b = {"t.summary": np.array([1.0, -10.5])}
    assert check_parity(a, b, relative=0.06)["t.summary"] == Parity(0.5, 0.05)
    with pytest.raises(ExportParityError, match=r"t\.summary.*0\.5"):
        check_parity(a, b, absolute=1e-3)
    with pytest.raises(ExportParityError, match=r"t\.summary"):
        check_parity(a, {"t.summary": np.array([1.0, np.nan])}, absolute=1e-3)


def test_wrapper_output_order_matches_names(tiny_ckpt: Path) -> None:
    w = ExportWrapper(load_student(tiny_ckpt).model)
    out = w(torch.rand(1, 3, 64, 128))
    assert w.output_names == NAMES
    assert [o.dim() for o in out] == [2, 4, 2, 4]


def _shrunk(experiment: str) -> dict[str, Any]:
    """The config of an experiment with a model small enough to export in seconds."""
    cfg: Any = OmegaConf.to_container(compose([f"experiment={experiment}"]), resolve=True)
    image = cfg["model"]["encoders"]["image"]
    image.update(model_name="convnext_atto", pretrained=False)
    cfg["model"]["neck"]["out_channels"] = 32
    if bev := cfg["model"].get("bev_encoder"):
        bev.update(out_channels=32, bev_size=[8, 8])
        bev.update({key: 1 for key in ("num_layers",) if key in bev})
    for task in cfg["tasks"].values():
        if "teacher" in task:
            task["hidden_dim"] = 32
        if "head" in task and "num_queries" in task["head"]:
            task["head"].update(num_queries=10, num_layers=2)
    cfg["data"]["image_size"] = [64, 128]
    return dict(cfg)


@pytest.mark.parametrize("experiment", sorted(p.stem for p in EXPERIMENTS.glob("*.yaml")))
def test_every_experiment_exports(experiment: str, tmp_path: Path) -> None:  # TC13
    """A new file in ``configs/experiment/`` is included here without editing this test."""
    cfg = _shrunk(experiment)
    dims = {t["teacher"]: 16 for t in cfg["tasks"].values() if "teacher" in t}
    torch.manual_seed(0)
    model = build_model(cfg["model"], cfg["tasks"], dims)
    state = {f"model.{k}": v for k, v in model.state_dict().items()}
    ckpt = tmp_path / "model.ckpt"
    torch.save({"hyper_parameters": cfg, "teacher_dims": dims, "state_dict": state}, ckpt)
    result = export(_cfg(ckpt, tmp_path / "out"))
    assert result.path.is_file()
    assert result.parity
