import math
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from omni_vision.cli.export import export
from omni_vision.config import compose
from omni_vision.core.errors import ConfigError, ExportParityError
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
