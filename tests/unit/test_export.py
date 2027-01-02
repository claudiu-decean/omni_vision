import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from omni_vision.cli.export import export
from omni_vision.config import compose
from omni_vision.core.errors import ConfigError, ExportParityError
from omni_vision.export import coreml
from omni_vision.export.onnx import export_onnx
from omni_vision.export.wrapper import ExportWrapper, check_parity
from omni_vision.tasks.base import Task


def test_coreml_on_non_darwin_raises(monkeypatch: pytest.MonkeyPatch) -> None:  # TC47
    monkeypatch.setattr("sys.platform", "linux")
    with pytest.raises(RuntimeError, match="macOS"):  # before the checkpoint is even read
        export(compose(["ckpt=missing.ckpt", "format=coreml"], config_name="export"))


@pytest.mark.parametrize("bad", ["format=tflite", "precision=int8"])
def test_unknown_export_option_lists_choices(bad: str) -> None:
    with pytest.raises(ConfigError, match="Use one of"):
        export(compose(["ckpt=missing.ckpt", bad], config_name="export"))


class _Task(Task):
    def __init__(self, **kw: Any) -> None:
        super().__init__("t", ["image"], **kw)


class _Model(nn.Module):
    bev_encoder = temporal = None

    def __init__(self, **tasks: nn.Module) -> None:
        super().__init__()
        self.tasks = nn.ModuleDict(tasks)


def test_a_task_exports_all_its_outputs_unless_it_says_otherwise() -> None:  # TC4
    task = _Task()
    out = {"a": torch.zeros(1), "b": torch.ones(1)}
    assert task.export_outputs(out) == out
    assert not task.training_only
    assert dict(task.export_angles) == {}


def test_training_only_tasks_are_left_out() -> None:  # TC4
    training = _Task()
    training.training_only = True
    wrapper = ExportWrapper(_Model(kept=_Task(), left_out=training))  # type: ignore[arg-type]
    assert wrapper.tasks == ["kept"]


def test_only_training_tasks_is_an_error() -> None:  # TC12
    task = _Task()
    task.training_only = True
    with pytest.raises(ConfigError, match="nothing to export"):
        ExportWrapper(_Model(aux=task))  # type: ignore[arg-type]


def test_parity_compares_an_angle_as_an_angle() -> None:  # TC11
    def boxes(yaw: float) -> dict[str, Any]:
        return {"t.boxes": np.array([[1.0, yaw]], dtype=np.float32)}

    want, got = boxes(math.pi - 1e-4), boxes(-math.pi + 1e-4)
    parity = check_parity(want, got, absolute=1e-3, angles={"t.boxes": 1})
    assert parity["t.boxes"].absolute == pytest.approx(2e-4, rel=0.01)
    with pytest.raises(ExportParityError):
        check_parity(want, got, absolute=1e-3)
    with pytest.raises(ExportParityError):  # the other columns are compared as before
        check_parity(want, got, absolute=1e-3, angles={"t.boxes": 0})
    with pytest.raises(ExportParityError):  # and a NaN still fails
        check_parity(want, boxes(float("nan")), absolute=1e-3, angles={"t.boxes": 1})


class _Bev(Task):
    reads_bev = True

    def __init__(self) -> None:
        super().__init__("bev", ["image"])

    def forward(self, f: Any) -> dict[str, Tensor]:
        return {"out": f}


class _PerCamera(_Bev):
    reads_bev = False


class _Detector(_Model):
    bev_encoder = True  # type: ignore[assignment]

    def sample_features(self, inputs: Any) -> Tensor:
        return torch.zeros(1, 2)  # [B, ...] of a BEV task, or [N, ...] of a per-camera one

    def forward(self) -> None:
        """Unused."""


def test_only_a_bev_task_loses_the_batch_axis() -> None:
    wrapper = ExportWrapper(_Detector(a=_Bev(), b=_PerCamera()))  # type: ignore[arg-type]
    bev, per_camera = wrapper(torch.zeros(1), torch.zeros(1))
    assert bev.shape == (2,)
    assert per_camera.shape == (1, 2)


class _Lying(nn.Module):
    """Returns its input, but claims another output for inputs of ones."""

    def __init__(self, offset: float) -> None:
        super().__init__()
        self.input_names, self.angles = ["x"], {"t.out": 0}
        self.offset = offset
        self.output_names: list[str] = []

    def forward(self, x: Tensor) -> tuple[Tensor, ...]:
        self.output_names = ["t.out"]
        return (x * 1,)

    def reference(self, x: Tensor) -> dict[str, Any]:
        self.output_names = ["t.out"]
        return {"t.out": x.numpy() + (self.offset if x[0, 0] == 1 else 0)}


def test_onnx_parity_is_checked_on_every_example(tmp_path: Path) -> None:
    examples = [{"x": torch.zeros(1, 2)}, {"x": torch.ones(1, 2)}]
    with pytest.raises(ExportParityError):
        export_onnx(_Lying(0.5), examples, tmp_path / "a.onnx")  # type: ignore[arg-type]
    wrong_first = examples[::-1]  # so that keeping the last error is not enough
    worst = export_onnx(_Lying(5e-4), wrong_first, tmp_path / "b.onnx")  # type: ignore[arg-type]
    assert worst["t.out"].absolute == pytest.approx(5e-4, rel=0.01)  # of all examples
    one = [{"x": torch.ones(1, 1)}]  # its only column is the angle
    export_onnx(_Lying(2 * math.pi), one, tmp_path / "c.onnx")  # type: ignore[arg-type]


class _Fake(nn.Module):
    """A detector as ``export_coreml`` sees it. Its one output has a score and a yaw."""

    def __init__(self) -> None:
        super().__init__()
        self.sample, self.input_names, self.angles = True, ["x"], {"t.out": 1}
        self.output_names = ["t.out"]
        self.model = nn.Module()
        self.model.bev_encoder = nn.Module()

    def reference(self, x: Tensor) -> dict[str, Any]:
        return {"t.out": np.array([[x.item(), 3.0]])}


def _check(
    monkeypatch: pytest.MonkeyPatch, off: tuple[str, int], by: tuple[float, float]
) -> list[tuple[str, int]]:
    """Export with a CoreML that is off ``by`` on one compute unit and example."""
    seen: list[tuple[str, int]] = []

    def predict(unit: str, inputs: Any, names: list[str]) -> dict[str, Any]:
        example = int(inputs["x"].item())
        seen.append((unit, example))
        wrong = np.array(by) if (unit, example) == off else 0.0
        return {names[0]: np.array([[example, 3.0]]) + wrong}

    monkeypatch.setattr(coreml, "convert", lambda *_, **__: None)
    monkeypatch.setattr(coreml, "load", lambda _, unit: unit)
    monkeypatch.setattr(coreml, "predict", predict)
    examples = [{"x": torch.tensor(float(i))} for i in range(3)]
    coreml.export_coreml(_Fake(), examples, Path("unused"), fp16=False)  # type: ignore[arg-type]
    return seen


@pytest.mark.parametrize("unit", ["CPU_ONLY", "ALL"])
@pytest.mark.parametrize("example", [0, 2])
def test_coreml_parity_is_checked_on_every_unit_and_example(
    monkeypatch: pytest.MonkeyPatch, unit: str, example: int
) -> None:
    with pytest.raises(ExportParityError):
        _check(monkeypatch, (unit, example), (2e-3, 0.0))


def test_coreml_parity_of_a_detector_compares_the_yaw_as_an_angle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _check(monkeypatch, ("ALL", 1), (5e-4, -2 * math.pi))
    assert sorted(seen) == [(u, i) for u in ("ALL", "CPU_ONLY") for i in range(3)]


@pytest.mark.skipif(sys.platform != "darwin", reason="CoreML needs macOS")
@pytest.mark.filterwarnings("ignore")  # coremltools emits its own deprecation warnings
def test_only_a_boolean_and_is_mapped(tmp_path: Path) -> None:
    class Flags(nn.Module):
        def forward(self, x: Tensor, y: Tensor) -> Tensor:
            return (x & y).float()

    flags = (torch.tensor([6, 5, 4], dtype=torch.int32), torch.tensor([1, 2, 3], dtype=torch.int32))
    with pytest.raises(NotImplementedError, match="and"):  # as logical_and it would be wrong
        coreml.convert(Flags(), flags, ["x", "y"], ["out"], tmp_path / "f.mlpackage", fp16=False)


@pytest.mark.skipif(sys.platform != "darwin", reason="CoreML needs macOS")
@pytest.mark.filterwarnings("ignore")  # coremltools emits its own deprecation warnings
def test_addcmul_exports_to_coreml(tmp_path: Path) -> None:
    class AddCMul(nn.Module):
        def forward(self, x: Tensor, a: Tensor, b: Tensor) -> Tensor:
            return torch.addcmul(x, a, b, value=0.5)

    class AddCMulDefault(nn.Module):
        def forward(self, x: Tensor, a: Tensor, b: Tensor) -> Tensor:
            return torch.addcmul(x, a, b)

    module = AddCMul().eval()
    inputs = (torch.randn(2, 3), torch.randn(2, 3), torch.randn(2, 3))
    with torch.no_grad():
        want = {"out": module(*inputs).numpy()}
    path = tmp_path / "addcmul.mlpackage"
    coreml.convert(module, inputs, ["x", "a", "b"], ["out"], path, fp16=False)
    model = coreml.load(path, "CPU_ONLY")
    got = coreml.predict(model, dict(zip(["x", "a", "b"], inputs, strict=True)), ["out"])
    check_parity(want, got, absolute=1e-5)

    # Default value=1 must preserve integer dtype through torch.export decomposition.
    int_inputs = (
        torch.tensor([1, 2, 3], dtype=torch.int32),
        torch.tensor([4, 5, 6], dtype=torch.int32),
        torch.tensor([2, 3, 4], dtype=torch.int32),
    )
    prog = torch.export.export(AddCMulDefault().eval(), int_inputs).run_decompositions(
        {torch.ops.aten.addcmul.default: coreml._addcmul}
    )
    out_tensor = prog.module()(*int_inputs)
    assert out_tensor.dtype == torch.int32
    assert torch.equal(out_tensor, torch.addcmul(*int_inputs))
