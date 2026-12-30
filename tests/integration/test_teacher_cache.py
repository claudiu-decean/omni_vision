import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file

from omni_vision.cache.reader import open_cache
from omni_vision.cli.cache_teachers import cache_teachers
from omni_vision.cli.train import resolve_run_config, train
from omni_vision.config import compose
from omni_vision.core.errors import ConfigError, TeacherCacheMismatchError
from omni_vision.data.datamodule import OmniDataModule
from omni_vision.training import module as module_mod
from omni_vision.training.checkpoint import load_student
from omni_vision.training.module import OmniLightningModule

pytestmark = pytest.mark.integration


@pytest.fixture
def cached(tiny_overrides: list[str], tmp_path: Path) -> tuple[list[str], Path]:
    root = tmp_path / "cache"
    overrides = [*tiny_overrides, f"teacher_provider.cache_dir='{root}'"]
    cache_teachers(compose(overrides), shard_size=8)
    return overrides, root


def _plain(overrides: list[str], *extra: str) -> dict[str, Any]:
    return resolve_run_config(compose([*overrides, *extra]))[0]


def test_cache_writes_fp16_shards_and_manifest(cached: tuple[list[str], Path]) -> None:  # TC49
    overrides, root = cached
    manifest = json.loads((root / "manifest.json").read_text())
    assert len(manifest["index"]) == 16 + 4  # train and val
    assert manifest["resolution"] == [64, 128]
    assert manifest["embed_dims"] == {"dinov3": 32, "siglip2": 32}
    assert manifest["teachers"]["siglip2"]["seed"] == 1
    assert manifest["transform_hash"]
    assert len(list((root / "dinov3").iterdir())) == 3  # 20 samples in shards of 8
    shard = load_file(root / "siglip2" / "shard-00000.safetensors")
    dense = shard["synthetic-train-0:CAM_SYNTHETIC/dense"]
    assert (dense.dtype, dense.shape) == (torch.float16, (32, 4, 8))
    with pytest.raises(ConfigError, match="already holds a cache"):
        cache_teachers(compose(overrides))


def test_offline_mode_loads_no_teacher_and_matches_online(  # TC50
    cached: tuple[list[str], Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    overrides, _ = cached
    plain = _plain(overrides)
    torch.manual_seed(0)
    online = OmniLightningModule(plain)

    def no_teacher(*_: Any, **__: Any) -> None:
        raise AssertionError("offline mode must not build a teacher")

    monkeypatch.setattr(module_mod, "build_teachers", no_teacher)
    off = _plain(overrides, "teacher_provider.mode=offline")
    cache = open_cache(off)
    offline = OmniLightningModule(off, teacher_dims=cache.dims)
    offline.model.load_state_dict(online.model.state_dict())
    data = OmniDataModule(off["data"], seed=off["seed"], cache=cache)
    data.setup()
    for batch in (next(iter(data.train_dataloader())), next(iter(data.val_dataloader()))):
        a, b = (m.compute_losses(batch, "val")[0] for m in (online, offline))
        torch.testing.assert_close(a, b, atol=1e-3, rtol=0)  # AC9.2 allows 1e-2

    cfg = compose([*overrides, "teacher_provider.mode=offline", "trainer.max_epochs=1"])
    _, trainer = train(cfg, tmp_path / "run")
    assert trainer.global_step == 4
    student = load_student(tmp_path / "run" / "checkpoints" / "last.ckpt")
    assert student.teacher_dims == {"dinov3": 32, "siglip2": 32}


def test_cache_is_read_from_loader_workers(cached: tuple[list[str], Path]) -> None:
    plain = _plain(cached[0], "teacher_provider.mode=offline", "data.num_workers=2")
    cache = open_cache(plain)
    cache.targets("synthetic-val-0:CAM_SYNTHETIC")  # an open file must not break pickling
    data = OmniDataModule(plain["data"], seed=plain["seed"], cache=cache)
    data.setup()
    assert next(iter(data.val_dataloader()))["teacher/dinov3/dense"].shape == (4, 32, 4, 8)


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ("data.image_size=[64,64]", r"resolution: cache has \[64, 128\], config needs \[64, 64\]"),
        ("teachers.siglip2.seed=9", r"teachers\.siglip2: cache has"),
        ("seed=7", "dataset: cache has"),
        ("data.augment=true", "augment"),
        ("teacher_provider.cache_dir=null", "cache_dir"),
        ("teacher_provider.cache_dir=nowhere", "no complete teacher cache"),
        ("data.num_train=17", r"1 of 17 samples.*synthetic-train-16"),
    ],
)
def test_cache_manifest_mismatch_or_aug_raises(  # TC51
    cached: tuple[list[str], Path], tmp_path: Path, override: str, match: str
) -> None:
    cfg = compose([*cached[0], "teacher_provider.mode=offline", override])
    with pytest.raises(TeacherCacheMismatchError, match=match):
        train(cfg, tmp_path / "run")


def test_cache_with_more_teachers_than_needed_is_fine(cached: tuple[list[str], Path]) -> None:
    plain = _plain(cached[0], "teacher_provider.mode=offline", "~tasks.distill_siglip2")
    assert open_cache(plain).dims == {"dinov3": 32}
    # but not the other way round
    smaller = _plain(
        cached[0], "+teachers.extra={name: tiny_vit}", "tasks.distill_siglip2.teacher=extra"
    )
    with pytest.raises(TeacherCacheMismatchError, match=r"teachers\.extra: not in the cache"):
        open_cache(smaller)


def test_values_too_large_for_fp16_are_refused(
    tiny_overrides: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from omni_vision.teachers.tiny import TinyViTTeacher

    forward = TinyViTTeacher.forward
    monkeypatch.setattr(
        TinyViTTeacher, "forward", lambda s, x: {k: v * 1e6 for k, v in forward(s, x).items()}
    )
    cfg = compose([*tiny_overrides, f"teacher_provider.cache_dir='{tmp_path / 'c'}'"])
    with pytest.raises(FloatingPointError, match="fp16"):
        cache_teachers(cfg)
    assert not (tmp_path / "c" / "manifest.json").exists()


def test_not_enough_disk_space_is_reported_first(
    tiny_overrides: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr("shutil.disk_usage", lambda _: SimpleNamespace(free=10))
    cfg = compose([*tiny_overrides, f"teacher_provider.cache_dir='{tmp_path / 'c'}'"])
    with pytest.raises(ConfigError, match="needs"):
        cache_teachers(cfg)
