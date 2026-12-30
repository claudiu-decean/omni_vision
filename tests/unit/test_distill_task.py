import pytest
import torch

from omni_vision.core.registry import build
from omni_vision.core.types import Features
from omni_vision.tasks.distill import DistillFeatureTask

C_N, C_S, D = 12, 16, 10


def _task(**kw: float) -> DistillFeatureTask:
    cfg = {"name": "distill_feature", "teacher": "t", "requires": ["image"], "hidden_dim": 8, **kw}
    task = build(
        "task", cfg, task_name="distill_t", dense_channels=C_N, summary_channels=C_S, teacher_dim=D
    )
    assert isinstance(task, DistillFeatureTask)
    return task


def _features(h: int = 4, w: int = 6) -> Features:
    return Features(dense=torch.rand(2, C_N, h, w), summary=torch.rand(2, C_S))


def test_distill_forward_shapes_and_attributes() -> None:
    task = _task(weight=0.5)
    out = task(_features())
    assert out["summary"].shape == (2, D)
    assert out["dense"].shape == (2, D, 4, 6)
    assert task.name == "distill_t"
    assert task.teacher == "t"
    assert task.requires == ("image",)
    assert task.weight == 0.5


def test_dense_loss_resizes_student_to_teacher_grid() -> None:  # TC20
    task = _task()
    out = task(_features(h=4, w=6))
    target = {"summary": torch.rand(2, D), "dense": torch.rand(2, D, 8, 12)}
    losses = task.loss(out, target)
    assert set(losses) == {"loss", "summary_cos", "summary_l1", "dense_cos"}
    assert all(v.ndim == 0 and torch.isfinite(v) for v in losses.values())
    torch.autograd.backward(losses["loss"])
    assert all(p.grad is not None for p in task.parameters())


def test_distill_loss_is_component_weighted_sum() -> None:
    task = _task(summary_cos_weight=2.0, summary_l1_weight=0.0, dense_cos_weight=3.0)
    out = task(_features())
    target = {"summary": torch.rand(2, D), "dense": torch.rand(2, D, 4, 6)}
    ls = task.loss(out, target)
    torch.testing.assert_close(ls["loss"], 2.0 * ls["summary_cos"] + 3.0 * ls["dense_cos"])


def test_perfect_prediction_has_zero_cosine_loss_and_unit_similarity() -> None:
    task = _task()
    out = task(_features())
    target = {k: v.detach() for k, v in out.items()}
    ls = task.loss(out, target)
    assert ls["summary_cos"].item() == pytest.approx(0.0, abs=1e-5)
    assert ls["dense_cos"].item() == pytest.approx(0.0, abs=1e-5)
    m = task.metrics(out, target)
    assert m["summary_cos_sim"].item() == pytest.approx(1.0, abs=1e-5)
    assert m["dense_cos_sim"].item() == pytest.approx(1.0, abs=1e-5)
    assert not m["summary_cos_sim"].requires_grad


def test_distill_loss_rejects_missing_target() -> None:
    task = _task()
    with pytest.raises(KeyError, match="dense"):
        task.loss(task(_features()), {"summary": torch.rand(2, D)})
