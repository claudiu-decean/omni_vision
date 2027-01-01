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


def test_no_validation_samples_are_needed_without_validation() -> None:
    change = {"overrides": ["data.num_val=0", "+trainer.limit_val_batches=0"]}
    assert len(load_plan(_cfg(second=change))) == 2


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
    # `second` only leads to `third`, and `backbone` only to `second`.
    third = {**third, "ckpt": str(tiny_ckpt)}
    assert [s.name for s in load_plan(_cfg(third=third, other={}))] == ["third", "other"]


def test_stages_and_lists_may_be_references() -> None:
    cfg = _cfg(backbone={"overrides": ["seed=5"]})
    OmegaConf.set_struct(cfg, False)
    cfg.shared, cfg.common = cfg.common, "${shared}"
    cfg.stages["copy"] = "${stages.backbone}"
    cfg.stages["same"] = {"overrides": "${stages.backbone.overrides}"}
    backbone, _, copy, same = load_plan(cfg)
    assert backbone.overrides == copy.overrides == same.overrides
    assert copy.overrides[-1] == "seed=5"
    cfg.stages[1] = {}
    assert [stage.name for stage in load_plan(cfg)][-1] == "1"
    cfg.common = "${nope}"
    with pytest.raises(ConfigError, match=r"common.*nope"):
        load_plan(cfg)
    cfg.common = []
    cfg.stages["bad"] = "${stages.nope}"
    with pytest.raises(ConfigError, match=r"stages\.bad"):
        load_plan(cfg)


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


@pytest.mark.parametrize(
    ("key", "value"), [("freeze", ["neck"]), ("init.ckpt", "a.ckpt"), ("ckpt_path", "a.ckpt")]
)
def test_an_experiment_cannot_set_what_the_pipeline_sets(
    monkeypatch: pytest.MonkeyPatch, key: str, value: Any
) -> None:
    def composed(overrides: list[str]) -> DictConfig:
        cfg = compose(overrides)
        OmegaConf.update(cfg, key, value)  # as an experiment file could
        return cfg

    monkeypatch.setattr("omni_vision.pipeline.plan.compose", composed)
    with pytest.raises(ConfigError, match=r"stages\.backbone: the training config sets freeze"):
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


def test_a_head_is_not_copied_to_another_teacher(tiny_ckpt: Path) -> None:
    init = {**INIT, "modules": [HEAD]}
    other = {"overrides": ["teachers.dinov3.seed=3"], "init": init}
    with pytest.raises(ConfigError, match=rf"second\.init\.modules: '{HEAD}' distills another"):
        load_plan(_cfg(second=other))
    with pytest.raises(ConfigError, match=rf"second\.init\.modules: '{HEAD}' distills another"):
        load_plan(_cfg(second={**other, "init": {**INIT, "modules": ["tasks"]}}))
    load_plan(_cfg(second={**other, "init": INIT}))  # only the encoder

    # The same teacher under another name, which a second task uses too.
    renamed = [
        "model.neck.out_channels=32",
        f"{HEAD}.hidden_dim=32",
        "~teachers.dinov3",
        "+teachers@teachers.t=tiny_vit",
        f"{HEAD}.teacher=t",
        "+tasks@tasks.extra=distill_dinov3",
        "tasks.extra.teacher=t",
    ]
    reuse = f"stages.backbone.ckpt='{tiny_ckpt}'"
    load_plan(_cfg(reuse, second={"overrides": renamed, "init": init}))


def test_heads_of_the_same_teacher_are_copied_whatever_the_other_tasks_do(tiny_ckpt: Path) -> None:
    ckpt = torch.load(tiny_ckpt, map_location="cpu", weights_only=True)
    ckpt["teacher_dims"]["siglip2"] = 48
    ckpt["hyper_parameters"]["teachers"]["siglip2"]["embed_dim"] = 48
    ckpt["hyper_parameters"]["teachers"]["dinov3"]["load_text"] = False  # does not change features
    torch.save(ckpt, tiny_ckpt)
    overrides = [
        "model.neck.out_channels=32",
        f"{HEAD}.hidden_dim=32",
        "tasks.distill_siglip2.teacher=dinov3",
    ]
    second = {"overrides": overrides, "init": {**INIT, "modules": [HEAD]}}
    cfg = _cfg(f"stages.backbone.ckpt='{tiny_ckpt}'", second=second)
    cfg.common = [o for o in cfg.common if o != "~tasks.distill_siglip2"]
    load_plan(cfg)


def test_checking_downloads_nothing_and_ignores_unused_teachers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_download(*_: object, **__: object) -> None:
        raise AssertionError("checking a plan must not download weights")

    monkeypatch.setattr("timm.models._builder.load_pretrained", no_download)
    monkeypatch.setattr("omni_vision.training.module.build_teachers", no_download)
    unused = ["+teachers@teachers.unused=tiny_vit", "+teachers.unused.wrong=1"]
    load_plan(_cfg(second={"overrides": ["model.encoders.image.pretrained=true", *unused]}))


def test_wandb_needs_its_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("omni_vision.pipeline.settings.find_spec", lambda _: None)
    with pytest.raises(ConfigError, match=r"stages\.second: logger=wandb needs"):
        load_plan(_cfg(second={"overrides": ["logger=wandb"]}))


def test_heads_are_told_apart_by_their_full_name() -> None:
    both = [
        "+teachers@teachers.u=tiny_vit",
        f"+tasks@{HEAD}_b=distill_dinov3",
        f"{HEAD}_b.teacher=u",
    ]
    changed = [*both, "teachers.dinov3.seed=3"]

    def plan(module: str) -> None:
        init = {**INIT, "modules": [module]}
        load_plan(_cfg(backbone={"overrides": both}, second={"overrides": changed, "init": init}))

    plan(f"{HEAD}_b")
    with pytest.raises(ConfigError, match=f"'{HEAD}' distills another"):
        plan(f"{HEAD}.summary_adaptor")  # a part of the head


def test_averaged_weights_need_ema_in_the_source() -> None:
    ema = {"init": {**INIT, "weights": "ema"}}
    load_plan(_cfg(backbone={"overrides": ["ema_decay=0.9"]}, second=ema))


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("optim.name=sgd", "adamw"),
        ("model.loss_weighting=uncertain", "loss_weighting.*uncertainty"),
        ("ema_decay=2", "ema_decay"),
        ("+trainer.max_epoch=3", "max_epoch"),
        ("teachers.dinov3.name=tiny", r"teachers\.dinov3.*tiny_vit"),
        ("trainer.monitor=val/los", r"trainer\.monitor.*val/loss"),
        ("trainer.monitor=val/other/x", r"trainer\.monitor.*distill_dinov3"),
        ("trainer.monitor=train/los", r"trainer\.monitor.*train/loss"),
        ("+trainer.check_val_every_n_epoch=5", "never validates"),
        ("trainer.max_epochs=0", "max_epochs"),
        ("logger.name=foo", "logger 'foo'.*mlflow"),
        ("+trainer.limit_train_batches=0", "limit_train_batches"),
        ("+data.seed=3", r"data has unknown settings: seed"),
        ("+data.split=val", r"data has unknown settings: split"),
        ("data.num_val=0", r"data\.num_val is 0"),
        ("+data.foo=1", r"data has unknown settings: foo"),
        ("+teachers.dinov3.emb=3", r"teachers\.dinov3 has unknown settings: emb"),
        ("optim.lr=abc", "abc"),
        ("optim.betas=[0.9]", "optim is not valid"),
        ("~optim.weight_decay", "weight_decay"),
        ("data.num_workers=-1", "num_workers"),
        ("seed=abc", "abc"),
        ("data.image_size=[48,128]", r"data\.image_size.*32"),
        ("data.batch_size=0", "batch_size"),
        ("data.name=synth", r"data\.name.*synthetic"),
        ("teacher_provider.mode=offline", "cache_dir"),
        ("+trainer.enable_checkpointing=0", "enable_checkpointing"),
        ("+trainer.fast_dev_run=true", "fast_dev_run"),
    ],
)
def test_wrong_settings_of_a_later_stage_fail_before_training(override: str, message: str) -> None:
    with pytest.raises(ConfigError, match=rf"(?s)stages\.second: .*{message}"):
        load_plan(_cfg(second={"overrides": [override]}))


def test_missing_data_fails_before_training() -> None:
    with pytest.raises(ConfigError, match=r"stages\.second: data\.root.*nowhere"):
        _plan(backbone=_split("last"), second=_split("last", "data.root=nowhere"))
    with pytest.raises(ConfigError, match=r"stages\.second: data\.val_split.*'oficial'"):
        _plan(backbone=_split("last"), second=_split("oficial"))


@pytest.mark.parametrize(
    "overrides",
    [
        [f"trainer.monitor=val/{HEAD[6:]}/summary_cos"],
        [f"trainer.monitor=train/{HEAD[6:]}/loss"],
        ["trainer.monitor=train/loss"],
        ["trainer.monitor=lr"],
        ["trainer.monitor=null"],
        ["trainer.monitor=ignored", "+trainer.limit_val_batches=0"],
        ["+trainer.check_val_every_n_epoch=5", "trainer.max_epochs=5"],
    ],
)
def test_valid_trainer_settings_are_accepted(overrides: list[str]) -> None:
    load_plan(_cfg(second={"overrides": overrides}))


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


NUSCENES = [
    "data=nuscenes_mini",
    "data.image_size=[64,128]",
    f"data.root='{Path(__file__).parent}'",
]


def _plan(*overrides: str, **stages: dict[str, Any]) -> Any:
    """``load_plan`` with the data chosen by each stage instead of by ``common``."""
    cfg = _cfg(*overrides, **stages)
    cfg.common = [o for o in cfg.common if not o.startswith("data")]
    return load_plan(cfg)


def _split(name: str, *extra: str) -> dict[str, Any]:
    return {"overrides": [*NUSCENES, f"data.val_split={name}", *extra]}


def test_a_folder_that_has_moved_is_reported(caplog: pytest.LogCaptureFixture) -> None:
    def cfg(root: str) -> dict[str, Any]:
        return {"seed": 0, "data": {"name": "image_folder", "root": root}}

    assert not leaks(cfg("moved"), cfg("."))
    assert "moved no longer exists" in caplog.text


def test_different_val_splits_fail_before_training(tiny_ckpt: Path) -> None:  # TC13
    with pytest.raises(ConfigError, match=r"stages\.second.*scene-0103, scene-0916.*'backbone'"):
        _plan(backbone=_split("last"), second=_split("official"))
    _plan(backbone=_split("last"), second=_split("last"))
    # The official val split names two scenes that `~data.val_scenes` must not hide.
    with pytest.raises(ConfigError, match=r"stages\.second.*scene-0103"):
        _plan(backbone=_split("last"), second=_split("official", "~data.val_scenes"))

    ckpt = torch.load(tiny_ckpt, map_location="cpu", weights_only=True)
    ckpt["hyper_parameters"]["data"] = {"name": "nuscenes", "version": "v1.0-mini", "val_scenes": 2}
    del ckpt["data_history"]
    torch.save(ckpt, tiny_ckpt)  # from before `val_split` existed, when it was always `last`
    reuse = f"stages.backbone.ckpt='{tiny_ckpt}'"
    with pytest.raises(ConfigError, match=r"stages\.second.*scene-0103"):
        _plan(reuse, second=_split("official"))


@pytest.fixture
def official_nuscenes(fake_nuscenes: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """``fake_nuscenes`` with a scene of the official train split and the two of the val split."""
    table = fake_nuscenes / "v1.0-mini" / "scene.json"
    text = table.read_text()
    for old, new in (("0000", "0061"), ("0001", "0103"), ("0002", "0916")):
        text = text.replace(f"scene-{old}", f"scene-{new}")
    table.write_text(text)
    monkeypatch.setenv("NUSCENES_ROOT", str(fake_nuscenes))
    return fake_nuscenes


@pytest.mark.usefixtures("official_nuscenes")
def test_the_shipped_pipeline_trains_a_backbone_and_then_the_detector() -> None:
    def plan(*changes: str) -> list[Stage]:
        return load_plan(compose(["pipeline=bevformer_v2", *changes], config_name="pipeline"))

    backbone, detector = plan()
    assert (backbone.name, detector.name) == ("backbone", "detector")
    first, second = (compose(list(stage.overrides)) for stage in (backbone, detector))
    assert set(first.tasks) == {"distill_dinov3", "distill_siglip2"}
    assert set(second.tasks) == {"detect_3d", "perspective"}
    assert first.data.val_split == second.data.val_split == "official"
    assert detector.init is not None
    assert (detector.init.stage, detector.init.ckpt) == ("backbone", "best")
    assert detector.init.modules == ("encoders.image",)
    assert second.run_name == "bevformer_v2"
    assert detector.freeze == ()
    frozen = plan("stages.detector.freeze=[encoders.image]")[1]
    assert frozen.freeze == ("encoders.image",)
    with pytest.raises(ConfigError, match=r"stages\.detector.*scene-0103.*'backbone'"):
        plan("stages.backbone.overrides=['experiment=poc_distill','data.val_split=last']")


def test_the_history_of_an_existing_checkpoint_counts(tiny_ckpt: Path) -> None:
    def data(split: str) -> dict[str, Any]:
        return {"name": "nuscenes", "version": "v1.0-mini", "val_split": split, "val_scenes": 2}

    ckpt = torch.load(tiny_ckpt, map_location="cpu", weights_only=True)
    official, last = ({"seed": 42, "data": data(split)} for split in ("official", "last"))
    ckpt["data_history"] = [official]
    torch.save(ckpt, tiny_ckpt)
    reuse = f"stages.second.ckpt='{tiny_ckpt}'"
    third = {**_split("official"), "init": {**INIT, "from": "second"}}
    # In the YAML, `second` starts from `backbone`; the checkpoint did not.
    _plan(reuse, backbone=_split("last"), third=third)
    fourth = {**_split("last"), "init": INIT}  # needs `backbone`, so that one is trained
    _plan(reuse, backbone=_split("last"), third=third, fourth=fourth)

    ckpt["data_history"] = [last, last, official]  # each scene is named once
    torch.save(ckpt, tiny_ckpt)
    with pytest.raises(
        ConfigError, match=r"'second' may have trained on: scene-0103, scene-0916\. "
    ):
        _plan(reuse, third=third)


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
