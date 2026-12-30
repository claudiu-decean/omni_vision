import pytest
import torch
from torch import nn

from omni_vision.core.registry import build
from omni_vision.core.types import teacher_key
from omni_vision.teachers.base import TeacherProvider, build_teachers
from omni_vision.teachers.tiny import TinyViTTeacher


def _tiny(**kw: int) -> TinyViTTeacher:
    t = build("teacher", {"name": "tiny_vit", **kw})
    assert isinstance(t, TinyViTTeacher)
    return t


def test_tiny_teacher_output_contract() -> None:
    t = _tiny(embed_dim=16)
    out = t(torch.rand(2, 3, 64, 96))
    assert out["summary"].shape == (2, 16)
    assert out["dense"].shape == (2, 16, 4, 6)
    assert t.embed_dim == 16
    assert t.patch_size == 16


def test_teacher_stays_eval_after_module_train() -> None:  # TC15 (teacher part)
    t = _tiny()
    holder = nn.ModuleDict({"t": t, "student": nn.Linear(2, 2)})
    holder.train()
    assert holder["student"].training
    assert not t.training
    assert all(not m.training for m in t.modules())
    assert all(not p.requires_grad for p in t.parameters())


def test_tiny_teacher_is_deterministic_for_a_seed() -> None:
    a, b = _tiny(seed=3), _tiny(seed=3)
    for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.equal(pa, pb)


def test_online_provider_runs_teachers_without_grad() -> None:
    provider = TeacherProvider({"a": _tiny(embed_dim=8)}, mode="online")
    image = torch.rand(1, 3, 32, 64, requires_grad=True)
    out = provider({"image": image})
    assert set(out) == {"a"}
    assert out["a"]["dense"].shape == (1, 8, 2, 4)
    assert not out["a"]["summary"].requires_grad


def test_offline_provider_reads_targets_from_batch() -> None:
    provider = TeacherProvider({"a": _tiny()}, mode="offline")
    s, d = torch.rand(1, 32), torch.rand(1, 32, 2, 2)
    out = provider({teacher_key("a", "summary"): s, teacher_key("a", "dense"): d})
    assert out["a"]["summary"] is s
    assert out["a"]["dense"] is d
    with pytest.raises(KeyError, match="teacher/a/summary"):
        provider({})


def test_provider_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="online"):
        TeacherProvider({}, mode="cached")  # type: ignore[arg-type]


def test_build_teachers_only_builds_requested() -> None:
    cfg = {"a": {"name": "tiny_vit", "embed_dim": 8}, "b": {"name": "unregistered"}}
    teachers = build_teachers(cfg, only=["a"])
    assert list(teachers) == ["a"]
    assert teachers["a"].embed_dim == 8
