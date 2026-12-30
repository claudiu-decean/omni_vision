"""The pipeline: checks before training."""

from pathlib import Path
from typing import Any

import pytest
import torch
from omegaconf import DictConfig, OmegaConf, open_dict

from omni_vision.config import compose
from omni_vision.core.errors import ConfigError
from omni_vision.pipeline.plan import load_plan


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
        ({"second": {"overrides": ["seeed=1"]}}, r"stages\.second\.overrides.*seeed"),
        ({"second": {"overrides": ["ckpt_path=x"]}}, r"stages\.second\.overrides.*ckpt_path"),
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


def test_stages_are_ordered_by_their_references() -> None:
    cfg = _cfg("stages.second.freeze=[encoders.image]")
    with open_dict(cfg):  # list the dependent stage first
        cfg.stages = {"second": cfg.stages.second, "backbone": cfg.stages.backbone}
    first, second = load_plan(cfg)
    assert (first.name, first.init) == ("backbone", None)
    assert second.init is not None
    assert second.init.stage == "backbone"
    assert second.freeze == ("encoders.image",)
    assert "data=synthetic" in first.overrides  # from `common`


def test_a_pipeline_needs_stages() -> None:
    with pytest.raises(ConfigError, match="stages"):
        load_plan(OmegaConf.create({"stages": {}}))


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
    with pytest.raises(ConfigError, match=r"stages\.second.*official.*backbone.*last"):
        _plan(backbone=_split("last"), second=_split("official"))
    with pytest.raises(ConfigError, match=r"stages\.second.*val_scenes"):
        _plan(backbone=_split("last"), second=_split("last", "data.val_scenes=3"))
    _plan(backbone=_split("last"), second=_split("last"))
    # Two train scenes of mini are val scenes of trainval, but not the other way around.
    full = _split("official", "data.version=v1.0-trainval")
    _plan(backbone=full, second=_split("official"))
    with pytest.raises(ConfigError, match=r"stages\.second.*trainval.*backbone.*mini"):
        _plan(backbone=_split("official"), second=full)

    ckpt = torch.load(tiny_ckpt, map_location="cpu", weights_only=True)
    ckpt["hyper_parameters"]["data"] = {"name": "nuscenes", "version": "v1.0-mini", "val_scenes": 2}
    torch.save(ckpt, tiny_ckpt)  # from before `val_split` existed, when it was always `last`
    reuse = f"stages.backbone.ckpt='{tiny_ckpt}'"
    with pytest.raises(ConfigError, match=r"stages\.second.*official.*backbone.*last"):
        _plan(reuse, second=_split("official"))


def test_image_folder_splits_matter_only_for_the_same_folder() -> None:
    def images(root: str, fraction: float) -> dict[str, Any]:
        data = ["data=image_folder", f"data.root={root}", f"data.val_fraction={fraction}"]
        return {"overrides": data}

    _plan(backbone=images("a", 0.1), second=images("a", 0.1))
    _plan(backbone=images("a", 0.1), second=images("b", 0.2))
    with pytest.raises(ConfigError, match=r"stages\.second.*val_fraction=0\.2.*val_fraction=0\.1"):
        _plan(backbone=images("a", 0.1), second=images("a", 0.2))


def test_val_splits_are_compared_along_the_whole_chain() -> None:
    third = {**_split("official"), "init": {**INIT, "from": "second"}}
    with pytest.raises(ConfigError, match=r"stages\.third.*backbone.*last"):
        _plan(backbone=_split("last"), second={"overrides": ["data=synthetic"]}, third=third)
