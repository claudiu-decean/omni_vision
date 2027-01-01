"""``cli.export`` for detectors: one ONNX file that is right for any camera rig (spec 81)."""

import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import onnx
import onnxruntime as ort
import pytest
import torch
from omegaconf import OmegaConf
from torch import Tensor

from omni_vision.cli.export import export
from omni_vision.components import build
from omni_vision.config import compose
from omni_vision.export.coreml import UNITS, convert, load, predict
from omni_vision.export.wrapper import ExportWrapper, check_parity, example_inputs
from omni_vision.models.bev.deformable import DeformableAttention
from omni_vision.models.omni import build_model
from omni_vision.tasks.base import Task
from omni_vision.training.checkpoint import load_student
from tests.integration.test_detector_train import BEVFORMER, TINY

pytestmark = pytest.mark.integration

ENCODERS = {"bevformer_v2": BEVFORMER, "ipm": ["model/bev_encoder=ipm"]}
CASES = [(name, history) for name in ENCODERS for history in ("[]", "[-1]")]


def _checkpoint(path: Path, encoder: str, history: str) -> Path:
    """An untrained detector, with noise so that layers that start at zero cannot hide errors."""
    small = [o for o in TINY if not o.startswith("data.history")]
    if encoder == "ipm":  # its settings replace those of bevformer_v2 before they are shrunk
        small.insert(1, "model/bev_encoder=ipm")
    extra = [o for o in ENCODERS[encoder] if not o.startswith("model/")]
    cfg = compose([*small, *extra, f"data.history={history}"])
    plain: Any = OmegaConf.to_container(cfg, resolve=True)
    torch.manual_seed(0)
    model = build_model(plain["model"], plain["tasks"], {})
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.02 * torch.randn_like(parameter))
    state = {f"model.{k}": v for k, v in model.state_dict().items()}
    torch.save({"hyper_parameters": plain, "teacher_dims": {}, "state_dict": state}, path)
    return path


@pytest.fixture(scope="module", params=CASES, ids=[f"{n}-history{h}" for n, h in CASES])
def exported(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Any:
    out = tmp_path_factory.mktemp("export")
    ckpt = _checkpoint(out / "detector.ckpt", *request.param)
    cfg = compose([f"ckpt='{ckpt}'", f"out_dir='{out}'"], config_name="export")
    return ckpt, export(cfg), request.param[1] != "[]"


def _sample(history: bool) -> dict[str, Tensor]:
    """A sample as the dataset gives it, not as the exporter makes its examples."""
    cfg = {"name": "synthetic_multiview", "history": [-1] if history else [], "num_val": 4}
    item = build("dataset", cfg, split="val", seed=3)[1]
    keys = ["image", "ego2img", *(("ego_motion", "history_valid") if history else ())]
    return {k: item[k] for k in keys}


def _compare(ckpt: Path, path: Path, inputs: Mapping[str, Tensor]) -> None:
    """The file against the batched model that training and evaluation use."""
    student = load_student(ckpt)
    with torch.no_grad():
        out = student.model({k: v[None] for k, v in inputs.items()}, tasks=["detect_3d"])
        wanted = cast(Task, student.model.tasks["detect_3d"]).export_outputs(out["detect_3d"])
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    assert [i.name for i in session.get_inputs()] == list(inputs)
    assert [o.name for o in session.get_outputs()] == ["detect_3d.scores", "detect_3d.boxes"]
    got = session.run(None, {k: v.numpy() for k, v in inputs.items()})
    want = {f"detect_3d.{k}": v[0].numpy() for k, v in wanted.items()}
    assert [g.shape for g in got] == [(12, 3), (12, 9)]
    got_by_name = dict(zip(want, got, strict=True))
    check_parity(want, got_by_name, absolute=1e-3, angles={"detect_3d.boxes": 6})


def test_detector_onnx_matches_pytorch(exported: Any) -> None:  # TC6
    ckpt, result, history = exported
    assert result.path.name == "omni_vision.onnx"
    assert all(p.absolute <= 1e-3 for p in result.parity.values())
    _compare(ckpt, result.path, _sample(history))


@pytest.mark.parametrize("rig", ["wider", "sees nothing"])
def test_detector_onnx_works_with_another_rig(exported: Any, rig: str) -> None:  # TC7
    ckpt, result, history = exported
    inputs = _sample(history)
    ego2img = inputs["ego2img"].clone()
    if rig == "wider":  # every camera sees more cells than the ring of the dataset
        ego2img[..., :2, :] *= 0.5
        ego2img[..., :2, :] += ego2img[..., 2:3, :] * torch.tensor([[32.0], [16.0]])
    else:
        ego2img[..., 2, 3] = -1000  # everything is behind the cameras
    _compare(ckpt, result.path, {**inputs, "ego2img": ego2img})


def test_exported_detector_has_no_perspective_head(exported: Any) -> None:  # TC8
    ckpt, result, _ = exported
    assert "perspective" in load_student(ckpt).model.tasks
    names = [i.name for i in onnx.load(result.path).graph.initializer]
    assert names
    assert not [n for n in names if "perspective" in n]


@pytest.mark.parametrize("encoder", ENCODERS)
def test_the_wrapper_handles_history_like_the_model(tmp_path: Path, encoder: str) -> None:
    """Two earlier frames, each with its own cameras, against the batched path of training."""
    student = load_student(_checkpoint(tmp_path / "detector.ckpt", encoder, "[-2,-1]"))
    inputs = example_inputs(student, 0)
    for frame, scale in enumerate((0.7, 0.85)):  # the current frame, the last, keeps its cameras
        inputs["ego2img"][frame, :, :2] *= scale
    wrapper = ExportWrapper(student.model)
    for valid in ([True, True], [False, True], [True, False]):
        inputs["history_valid"] = torch.tensor(valid)
        got = wrapper.reference(*(inputs[n] for n in wrapper.input_names))
        with torch.no_grad():
            batched = {k: v[None] for k, v in inputs.items()}
            out = student.model(batched, tasks=["detect_3d"])["detect_3d"]
        task = cast(Task, student.model.tasks["detect_3d"])
        want = {f"detect_3d.{k}": v[0].numpy() for k, v in task.export_outputs(out).items()}
        check_parity(want, got, absolute=1e-5, angles=wrapper.angles)


def test_the_examples_differ_in_all_that_tracing_could_fix(tmp_path: Path) -> None:
    student = load_student(_checkpoint(tmp_path / "detector.ckpt", "ipm", "[-1]"))
    traced, blind, moved = (example_inputs(student, seed) for seed in (0, 1, 2))
    assert not torch.equal(traced["ego_motion"][:, :3, :3], moved["ego_motion"][:, :3, :3])
    for other in (blind, moved):
        for name in ("image", "ego2img", "ego_motion"):
            assert not torch.equal(traced[name], other[name]), name
    assert traced["history_valid"].all()
    assert moved["history_valid"].all()
    assert not blind["history_valid"].any()


@pytest.mark.skipif(sys.platform != "darwin", reason="CoreML needs macOS")
@pytest.mark.filterwarnings("ignore")  # coremltools emits its own deprecation warnings
def test_attention_is_right_on_the_coreml_cpu(tmp_path: Path) -> None:  # TC18
    """At the size of the detector, and no smaller: only there did a 4-D softmax go wrong."""
    torch.manual_seed(0)
    attention = DeformableAttention(256, num_levels=4, num_references=4, num_heads=8, num_points=2)
    torch.nn.init.normal_(attention.offsets.weight, std=0.05)
    torch.nn.init.normal_(attention.weights.weight, std=0.1)
    strides = (8, 16, 32, 64)
    maps = [torch.rand(6, 256, -(-448 // s), -(-800 // s)) for s in strides]
    query = torch.randn(6, 2500, 256)
    reference = torch.rand(6, 2500, 4, 2) * torch.tensor([800.0, 448.0])
    seen = torch.rand(6, 2500, 4) > 0.3
    inputs = (query, reference, seen, *maps)

    class Call(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attention = attention

        def forward(self, q: Tensor, r: Tensor, s: Tensor, *levels: Tensor) -> Tensor:
            out: Tensor = self.attention(q, r, levels, strides, s)
            return out

    module = Call().eval()
    with torch.no_grad():
        want = {"out": module(*inputs).numpy()}
    names = [f"x{i}" for i in range(len(inputs))]
    convert(module, inputs, names, ["out"], tmp_path / "a.mlpackage", fp16=False)
    model = load(tmp_path / "a.mlpackage", UNITS[0])
    check_parity(
        want, predict(model, dict(zip(names, inputs, strict=True)), ["out"]), absolute=1e-3
    )


@pytest.mark.skipif(sys.platform != "darwin", reason="CoreML needs macOS")
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(("encoder", "history"), CASES)
def test_detector_coreml_matches_pytorch(
    tmp_path: Path, encoder: str, history: str
) -> None:  # TC19
    ckpt = _checkpoint(tmp_path / "detector.ckpt", encoder, history)
    settings = [f"ckpt='{ckpt}'", f"out_dir='{tmp_path}'", "format=coreml"]
    result = export(compose(settings, config_name="export"))
    assert list(result.parity) == ["detect_3d.scores", "detect_3d.boxes"]
    assert all(p.absolute <= 1e-3 for p in result.parity.values())
    inputs = _sample(history != "[]")  # another rig than any of the examples
    student = load_student(ckpt)
    with torch.no_grad():
        batched = {k: v[None] for k, v in inputs.items()}
        out = student.model(batched, tasks=["detect_3d"])["detect_3d"]
    task = cast(Task, student.model.tasks["detect_3d"])
    want = {f"detect_3d.{k}": v[0].numpy() for k, v in task.export_outputs(out).items()}
    names = [n.replace(".", "_") for n in want]
    for units in UNITS:
        got = predict(load(result.path, units), inputs, names)
        by_name = dict(zip(want, got.values(), strict=True))
        check_parity(want, by_name, absolute=1e-3, angles={"detect_3d.boxes": 6})


def test_the_command_checks_three_examples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[int] = []

    def check(_: object, examples: list[object], __: Path) -> dict[str, object]:
        seen.append(len(examples))
        return {}

    monkeypatch.setattr("omni_vision.cli.export.export_onnx", check)
    ckpt = _checkpoint(tmp_path / "detector.ckpt", "ipm", "[]")
    export(compose([f"ckpt='{ckpt}'", f"out_dir='{tmp_path}'"], config_name="export"))
    assert seen == [3]
