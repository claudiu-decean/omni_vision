from pathlib import Path

import pytest
from hydra import initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.errors import HydraException
from omegaconf import OmegaConf

from omni_vision.config import CONFIG_DIR, active_teachers, compose, find_config_dir, validate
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


def test_compose_leaves_a_running_hydra_app_as_it_was() -> None:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        running = GlobalHydra.instance().hydra
        assert running is not None
        compose()
        assert GlobalHydra.instance().hydra is running
        with pytest.raises(HydraException):
            compose(["no_such_setting=1"])
        assert GlobalHydra.instance().hydra is running


@pytest.mark.parametrize(
    "changes",
    [["model.temporal.history=[-2]"], ["model.temporal=null"], ["model.temporal.history=[]"]],
)
def test_the_model_must_fuse_the_earlier_frames_of_the_data(changes: list[str]) -> None:
    with pytest.raises(ConfigError, match=r"data\.history is \[-1\], but model\.temporal\.history"):
        validate(compose(["experiment=bevformer_v2", *changes]))
    validate(compose(["experiment=bevformer_v2", "data.history=[]", "model.temporal=null"]))
    validate(compose(["experiment=bevformer_v2", "data.history=[-4,-1]"]))


def test_the_large_detector_fits_together() -> None:
    cfg = compose(["experiment=bevformer_v2_base"])
    validate(cfg)
    encoder = cfg.model.bev_encoder
    assert (encoder.bev_size, encoder.num_layers) == ([200, 200], 6)
    assert encoder.recompute_layers
    assert cfg.data.image_size == [640, 1600]
    assert cfg.tasks.detect_3d.head.num_queries == 900
    assert cfg.trainer.monitor == "val/detect_3d/NDS"
    assert cfg.optim.warmup_steps == 500
    small = compose(["experiment=bevformer_v2"])
    assert not small.model.bev_encoder.recompute_layers
    assert set(cfg.tasks) == set(small.tasks)
