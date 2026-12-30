import re
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from omni_vision.config import CONFIG_DIR, active_teachers, compose, validate
from omni_vision.core.errors import ConfigError

pytestmark = pytest.mark.integration

GROUPS = ["model", "teachers", "tasks", "data", "trainer", "logger", "optim", "experiment"]


def _options(group: str) -> list[str]:
    return sorted(p.stem for p in (CONFIG_DIR / group).glob("*.yaml"))


def test_config_dir_exists() -> None:
    assert (CONFIG_DIR / "config.yaml").is_file()
    for g in GROUPS:
        assert _options(g), f"config group {g} has no options"


def test_compose_poc_distill_has_all_components_and_no_missing() -> None:
    cfg = compose(["experiment=poc_distill"])
    assert cfg.model.encoders.image.name
    assert cfg.model.neck.name
    assert set(cfg.tasks) == {"distill_dinov3", "distill_siglip2"}
    assert {t.teacher for t in cfg.tasks.values()} <= set(cfg.teachers)
    assert cfg.data.name
    assert cfg.trainer.accelerator
    assert cfg.logger.name
    assert OmegaConf.missing_keys(cfg) == set()
    validate(cfg)
    assert active_teachers(cfg) == ["dinov3", "siglip2"]


def test_poc_uses_wide_448x256_input() -> None:
    cfg = compose(["experiment=poc_distill"])
    assert list(cfg.data.image_size) == [256, 448]  # H, W


def test_overrides_are_applied() -> None:
    cfg = compose(["tasks.distill_siglip2.weight=0.5", "data.batch_size=8"])
    assert cfg.tasks.distill_siglip2.weight == 0.5
    assert cfg.data.batch_size == 8


def test_task_can_be_removed_by_override() -> None:
    cfg = compose(["~tasks.distill_siglip2"])
    assert set(cfg.tasks) == {"distill_dinov3"}
    validate(cfg)
    assert active_teachers(cfg) == ["dinov3"]  # the unused teacher is not loaded


def test_removing_teacher_but_not_its_task_fails_validation() -> None:
    cfg = compose(["~teachers.siglip2"])
    with pytest.raises(ConfigError, match="distill_siglip2"):
        validate(cfg)


@pytest.mark.parametrize(("trainer", "batch"), [("cpu", 8), ("mps", 16), ("cuda", 64)])
def test_poc_batch_size_follows_trainer(trainer: str, batch: int) -> None:
    cfg = compose(["experiment=poc_distill", f"trainer={trainer}"])
    assert cfg.data.batch_size == batch


def test_all_trainer_options_share_keys() -> None:
    keys = {o: set(compose([f"trainer={o}"]).trainer) for o in _options("trainer")}
    assert len({frozenset(k) for k in keys.values()}) == 1, keys


@pytest.mark.parametrize(
    ("group", "option"),
    [
        (g, o)
        for g in ["model", "data", "trainer", "logger", "optim", "experiment"]
        for o in _options(g)
    ]
    + [("teachers@teachers.dinov3", o) for o in _options("teachers")]
    + [("tasks@tasks.distill_dinov3", o) for o in _options("tasks")],
)
def test_every_config_group_option_composes(group: str, option: str) -> None:
    cfg = compose([f"{group}={option}"])
    assert cfg is not None


def test_compose_has_no_hydra_target_keys() -> None:
    text = "\n".join(p.read_text() for p in Path(CONFIG_DIR).rglob("*.yaml"))
    assert "_target_" not in text


@pytest.mark.parametrize("option", ["dinov3_vitb16", "siglip2_base"])
def test_teacher_revisions_are_commit_hashes(option: str) -> None:  # TC61
    revision = compose([f"teachers@teachers.dinov3={option}"]).teachers.dinov3.revision
    assert re.fullmatch(r"[0-9a-f]{40}", revision), "a branch name could change under us"
