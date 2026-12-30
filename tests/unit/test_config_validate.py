from pathlib import Path

import pytest
from omegaconf import OmegaConf

from omni_vision.config import active_teachers, find_config_dir, validate
from omni_vision.core.errors import ConfigError


def _cfg(tasks: dict[str, str], teachers: list[str]) -> object:
    return OmegaConf.create(
        {
            "tasks": {k: {"name": "distill_feature", "teacher": v} for k, v in tasks.items()},
            "teachers": {t: {"name": t} for t in teachers},
        }
    )


def test_active_teachers_are_those_referenced_by_tasks() -> None:
    cfg = _cfg({"distill_dinov3": "dinov3"}, ["dinov3", "siglip2"])
    assert active_teachers(cfg) == ["dinov3"]  # type: ignore[arg-type]


def test_validate_rejects_task_pointing_to_missing_teacher() -> None:
    cfg = _cfg({"distill_siglip2": "siglip2"}, ["dinov3"])
    with pytest.raises(ConfigError, match=r"tasks\.distill_siglip2\.teacher.*'siglip2'.*dinov3"):
        validate(cfg)  # type: ignore[arg-type]


def test_validate_rejects_non_mapping_group_entry() -> None:
    cfg = OmegaConf.create({"tasks": {}, "teachers": {"dinov3": "siglip2_base"}})
    with pytest.raises(ConfigError, match=r"teachers\.dinov3.*teachers@teachers\.dinov3="):
        validate(cfg)


def test_validate_accepts_config_without_tasks() -> None:
    validate(OmegaConf.create({"teachers": {}}))


def test_find_config_dir_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="config tree not found"):
        find_config_dir([tmp_path / "a", tmp_path / "b"])
