"""The pipeline: checks before training."""

from pathlib import Path
from typing import Any

import pytest
import torch
from omegaconf import DictConfig, OmegaConf, open_dict

from omni_vision.config import compose
from omni_vision.core.errors import ConfigError
from omni_vision.pipeline.plan import Stage, StageInit, load_plan
from omni_vision.pipeline.splits import leaks


def _cfg(*overrides: str, **stages: dict[str, Any]) -> DictConfig:
    cfg = compose(["pipeline=tiny", *overrides], config_name="pipeline")
    with open_dict(cfg):
        for name, stage in stages.items():
            cfg.stages[name] = {**cfg.stages.get(name, {}), **stage}
    return cfg


INIT = {"from": "backbone", "modules": ["encoders.image"]}


@pytest.mark.parametrize(
    ("stages", "message"),
    [
        ({"second": {"init": {**INIT, "from": "bone"}}}, r"second\.init\.from.*'bone'.*backbone"),
        ({"backbone": {"init": {**INIT, "from": "second"}}}, r"cycle.*backbone.*second"),
        ({"second": {"init": {**INIT, "from": "second"}}}, r"cycle.*second"),
        ({"second": {"init": {"modules": ["neck"]}}}, r"second\.init\.from is missing"),
        ({"second": {"init": {**INIT, "modules": ["nek"]}}}, r"second\.init\.modules.*'nek'"),
        (
            {"second": {"init": {**INIT, "modules": "neck"}}},
            r"second\.init\.modules must be a list",
        ),
        ({"second": {"init": {**INIT, "ckpt": "first"}}}, r"second\.init\.ckpt.*best, last"),
        ({"second": {"init": {**INIT, "weights": "x"}}}, r"second\.init\.weights.*auto, ema, raw"),
        ({"second": {"init": {**INIT, "modules": ["fusion"]}}}, r"'backbone' has no weights"),
        ({"second": {"freeze": ["nek"]}}, r"second\.freeze.*'nek'"),
        ({"second": {"freez": []}}, r"stages\.second.*freez.*Available: .*freeze"),
        ({"second": {"overrides": ["seeed=1"]}}, r"stages\.second: .*seeed"),
        ({"second": {"overrides": ["ckpt_path=x"]}}, r"stages\.second\.overrides.*ckpt_path"),
        ({"second": {"overrides": ["freeze=[neck]"]}}, r"stages\.second\.overrides.*freeze"),
        ({"second": {"overrides": ["~init"]}}, r"stages\.second\.overrides sets 'init'"),
        ({"second": {"overrides": ["hydra.run.dir=x"]}}, r"stages\.second\.overrides.*hydra"),
        ({"second": {"overrides": ["hydra/launcher=x"]}}, r"stages\.second\.overrides.*hydra"),
        ({"second": {"overrides": "seed=1"}}, r"second\.overrides must be a list.*'seed=1'"),
        (
            {"second": {"freeze": ["encoders", "neck", "tasks"]}},
            r"second\.freeze.*nothing to train",
        ),
        ({"second": {"init": {**INIT, "weights": "ema"}}}, r"second\.init\.weights.*ema_decay"),
        (
            {"backbone": {"overrides": ["+trainer.enable_checkpointing=false"]}},
            r"stages\.backbone.*enable_checkpointing",
        ),
        ({"second": {"overrides": ["model.encoders.image.model_name=x"]}}, r"stages\.second: .*x"),
        ({"second": {"overrides": ["+init.ckpt=x"]}}, r"stages\.second\.overrides.*init\.ckpt"),
        ({"second": {"overrides": ["trainer.accelerator=tpu"]}}, r"stages\.second"),
        ({"second": {"init": {**INIT, "modules": []}}}, r"second\.init\.modules is empty"),
        ({"second": {"init": "backbone"}}, r"second\.init is 'backbone'.*from"),
        ({"a/b": {}}, r"stage name 'a/b'"),
        ({"backbone": {"ckpt": "nope.ckpt"}}, r"backbone\.ckpt: .*nope\.ckpt"),
    ],
)
def test_bad_reference_cycle_or_module_fails_before_training(  # TC11
    stages: dict[str, dict[str, Any]], message: str
) -> None:
    with pytest.raises(ConfigError, match=f"(?s){message}"):
        load_plan(_cfg(**stages))


def test_stages_are_ordered_and_complete(tmp_path: Path) -> None:
    cfg = _cfg()
    with open_dict(cfg):  # list the dependent stage first
        cfg.stages = {"second": {"init": {"from": "backbone"}}, "backbone": cfg.stages.backbone}
    common = tuple(cfg.common)
    init = StageInit("backbone", ckpt="best", weights="auto", modules=("encoders.image",))
    assert load_plan(cfg) == [
        Stage("backbone", common, ckpt=None, init=None, freeze=()),
        Stage("second", common, ckpt=None, init=init, freeze=()),
    ]


def test_an_existing_checkpoint_is_kept_as_an_absolute_path(
    tiny_ckpt: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tiny_ckpt.parent)
    backbone, _ = load_plan(_cfg(f"stages.backbone.ckpt={tiny_ckpt.name}"))
    assert backbone.ckpt == tiny_ckpt


def test_only_stages_that_are_needed_are_kept(tiny_ckpt: Path) -> None:
    third = {"init": {**INIT, "from": "second"}, "overrides": ["model.neck.out_channels=64"]}
    cfg = _cfg(f"stages.second.ckpt='{tiny_ckpt}'", third=third)
    assert [s.name for s in load_plan(cfg)] == ["second", "third"]
    with pytest.raises(ConfigError, match="nothing to train"):
        load_plan(_cfg(f"stages.second.ckpt='{tiny_ckpt}'"))


def test_overrides_may_refer_to_the_training_config() -> None:
    cfg = _cfg(second={"overrides": ["data.batch_size=${trainer.batch_size}"]})
    assert load_plan(cfg)[1].overrides[-1] == "data.batch_size=${trainer.batch_size}"


@pytest.mark.parametrize("cfg", [{}, {"stages": {}}, {"stages": None}, {"stages": ["a"]}])
def test_a_pipeline_needs_stages(cfg: dict[str, Any]) -> None:
    with pytest.raises(ConfigError, match="stages must"):
        load_plan(OmegaConf.create(cfg))


def test_common_must_be_a_list() -> None:
    with pytest.raises(ConfigError, match=r"common must be a list.*'trainer=cpu'"):
        load_plan(_cfg("common='trainer=cpu'"))


def test_an_experiment_cannot_set_what_the_pipeline_sets(monkeypatch: pytest.MonkeyPatch) -> None:
    def composed(overrides: list[str]) -> DictConfig:
        cfg = compose(overrides)
        cfg.freeze = ["neck"]  # as an experiment file could
        return cfg

    monkeypatch.setattr("omni_vision.pipeline.plan.compose", composed)
    with pytest.raises(ConfigError, match=r"stages\.backbone.*freeze"):
        load_plan(_cfg())


HEAD = "tasks.distill_dinov3"


def test_shapes_of_task_heads_are_compared(tiny_ckpt: Path) -> None:
    init = {**INIT, "modules": ["encoders.image", HEAD]}
    same_neck = {"overrides": [], "init": init}
    load_plan(_cfg(second=same_neck))
    other = {"overrides": [f"{HEAD}.hidden_dim=64"], "init": init}
    with pytest.raises(ConfigError, match=rf"(?s)second\.init\.modules: '{HEAD}'.*size mismatch"):
        load_plan(_cfg(second=other))
    # The checkpoint knows the size of its teacher: 32.
    tiny = ["model.neck.out_channels=32", f"{HEAD}.hidden_dim=32"]
    reuse = f"stages.backbone.ckpt='{tiny_ckpt}'"
    load_plan(_cfg(reuse, second={"overrides": tiny, "init": init}))
    with pytest.raises(ConfigError, match=rf"(?s)second\.init\.modules: '{HEAD}'.*size mismatch"):
        load_plan(_cfg(reuse, second={**other, "overrides": [*tiny, f"{HEAD}.hidden_dim=64"]}))


def test_a_wrong_existing_checkpoint_names_the_stage(tiny_ckpt: Path) -> None:
    reuse = f"stages.backbone.ckpt='{tiny_ckpt}'"
    with pytest.raises(ConfigError, match=r"stages\.second\.init\.weights: .*no EMA weights"):
        load_plan(_cfg(reuse, "stages.second.init.weights=ema"))
    tiny_ckpt.write_bytes(b"not a checkpoint")
    with pytest.raises(ConfigError, match=r"stages\.backbone\.ckpt: "):
        load_plan(_cfg(reuse))


def test_shape_mismatch_between_stages_fails_before_training(tiny_ckpt: Path) -> None:  # TC12
    neck = {"init": {**INIT, "modules": ["encoders.image", "neck"]}}
    with pytest.raises(ConfigError, match=r"(?s)second\.init\.modules: 'neck'.*'backbone'.*size"):
        load_plan(_cfg(second=neck))
    other = {"overrides": ["model.encoders.image.model_name=resnet18"]}
    with pytest.raises(ConfigError, match=r"second\.init\.modules: 'encoders\.image'"):
        load_plan(_cfg(second=other))
    with pytest.raises(ConfigError, match=r"second\.init\.modules: 'encoders\.image'"):
        load_plan(_cfg(f"stages.backbone.ckpt='{tiny_ckpt}'", second=other))


NUSCENES = ["data=nuscenes_mini", "data.image_size=[64,128]"]


def _plan(*overrides: str, **stages: dict[str, Any]) -> Any:
    """``load_plan`` with the data chosen by each stage instead of by ``common``."""
    cfg = _cfg(*overrides, **stages)
    cfg.common = [o for o in cfg.common if not o.startswith("data")]
    return load_plan(cfg)


def _split(name: str, *extra: str) -> dict[str, Any]:
    return {"overrides": [*NUSCENES, f"data.val_split={name}", *extra]}


def test_different_val_splits_fail_before_training(tiny_ckpt: Path) -> None:  # TC13
    with pytest.raises(ConfigError, match=r"stages\.second.*scene-0103, scene-0916.*'backbone'"):
        _plan(backbone=_split("last"), second=_split("official"))
    _plan(backbone=_split("last"), second=_split("last"))
    # The official val split names two scenes that `~data.val_scenes` must not hide.
    with pytest.raises(ConfigError, match=r"stages\.second.*scene-0103"):
        _plan(backbone=_split("last"), second=_split("official", "~data.val_scenes"))

    ckpt = torch.load(tiny_ckpt, map_location="cpu", weights_only=True)
    ckpt["hyper_parameters"]["data"] = {"name": "nuscenes", "version": "v1.0-mini", "val_scenes": 2}
    torch.save(ckpt, tiny_ckpt)  # from before `val_split` existed, when it was always `last`
    reuse = f"stages.backbone.ckpt='{tiny_ckpt}'"
    with pytest.raises(ConfigError, match=r"stages\.second.*scene-0103"):
        _plan(reuse, second=_split("official"))


FULL = "v1.0-trainval"


@pytest.mark.parametrize(
    ("source", "target", "leaked"),
    [
        (("official", "v1.0-mini", 2), ("official", FULL, 2), ["scene-0553", "scene-0796"]),
        (("official", FULL, 2), ("official", "v1.0-mini", 2), []),
        (("last", "v1.0-mini", 3), ("last", "v1.0-mini", 2), []),  # validates on fewer scenes
        (("last", "v1.0-mini", 2), ("last", "v1.0-mini", 3), ["scene-1077"]),
        (("last", "custom", 2), ("last", "custom", 2), []),
        (("last", "custom", 2), ("last", "custom", 3), ["other data.val_split settings"]),
    ],
)
def test_leaks_are_found_by_scene(source: Any, target: Any, leaked: list[str]) -> None:
    def cfg(split: str, version: str, count: int) -> dict[str, Any]:
        data = {"name": "nuscenes", "root": "x", "version": version}
        return {"seed": 0, "data": {**data, "val_split": split, "val_scenes": count}}

    found = leaks(cfg(*source), cfg(*target))
    assert found == leaked


def test_image_folder_splits_must_be_the_same_for_the_same_folder() -> None:
    def cfg(root: str, fraction: float = 0.1, seed: int = 0) -> dict[str, Any]:
        return {
            "seed": seed,
            "data": {"name": "image_folder", "root": root, "val_fraction": fraction},
        }

    assert not leaks(cfg("a"), cfg("./a"))
    assert not leaks(cfg("a"), cfg("b", 0.2, seed=7))
    assert leaks(cfg("a"), cfg("./a", 0.2))
    assert leaks(cfg("a"), cfg("a", seed=7))
    assert not leaks(cfg("a"), {"seed": 0, "data": {"name": "synthetic"}})


def test_val_splits_are_compared_along_the_whole_chain() -> None:
    third = {**_split("official"), "init": {**INIT, "from": "second"}}
    with pytest.raises(ConfigError, match=r"stages\.third.*'backbone'"):
        _plan(backbone=_split("last"), second={"overrides": ["data=synthetic"]}, third=third)
