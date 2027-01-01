"""``init``: start named modules from another run's checkpoint."""

from pathlib import Path
from typing import Any, cast

import lightning as pl
import pytest
import torch
from omegaconf import OmegaConf, open_dict

from omni_vision.cli.train import train, warn_about_leaks
from omni_vision.config import compose, validate
from omni_vision.core.errors import ConfigError
from omni_vision.models.omni import OmniModel
from omni_vision.training.checkpoint import data_history, init_modules
from omni_vision.training.module import OmniLightningModule

ENCODER = "encoders.image."


@pytest.fixture
def ema_ckpt(tiny_ckpt: Path) -> Path:
    """``tiny_ckpt`` with averaged weights that differ from the raw ones."""
    ckpt = torch.load(tiny_ckpt, map_location="cpu", weights_only=True)
    raw = {k.removeprefix("model."): v for k, v in ckpt["state_dict"].items()}
    ckpt["ema"] = {k: v + 1 for k, v in raw.items() if not k.startswith("teachers.")}
    torch.save(ckpt, tiny_ckpt)
    return tiny_ckpt


class _Start(pl.Callback):
    """The student's weights and the optimizer state just before the first step."""

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        assert isinstance(pl_module, OmniLightningModule)
        self.weights = {k: v.clone() for k, v in pl_module.model.state_dict().items()}
        self.step = trainer.global_step
        self.optimizer_state = dict(trainer.optimizers[0].state)


def _start(overrides: list[str], out_dir: Path, *extra: str) -> _Start:
    start = _Start()
    steps = ["+trainer.max_steps=1", "+trainer.limit_val_batches=0"]
    train(compose([*overrides, *steps, *extra]), out_dir, [start])
    return start


def _model(overrides: list[str], tmp_path: Path) -> OmniModel:
    module, _ = train(
        compose([*overrides, "+trainer.max_steps=1", "+trainer.limit_val_batches=0"]), tmp_path
    )
    return module.model


@pytest.mark.parametrize(("weights", "key"), [("auto", "ema"), ("ema", "ema"), ("raw", "raw")])
def test_init_loads_only_named_modules_and_prefers_ema(
    tiny_overrides: list[str], ema_ckpt: Path, tmp_path: Path, weights: str, key: str
) -> None:  # TC6
    ckpt = torch.load(ema_ckpt, map_location="cpu", weights_only=True)
    raw = {k.removeprefix("model."): v for k, v in ckpt["state_dict"].items()}
    source = ckpt["ema"] if key == "ema" else raw
    other_seed = [*tiny_overrides, "seed=7"]
    plain = _start(other_seed, tmp_path / "plain").weights
    start = _start(
        other_seed, tmp_path / "init", f"init.ckpt='{ema_ckpt}'", f"init.weights={weights}"
    )
    for k, v in start.weights.items():
        assert torch.equal(v, source[k] if k.startswith(ENCODER) else plain[k]), k
    assert any(not torch.equal(v, source[k]) for k, v in plain.items() if k.startswith(ENCODER))
    assert start.step == 0
    assert not start.optimizer_state


def test_init_then_freeze_keeps_the_checkpoint_weights(
    tiny_overrides: list[str], tiny_ckpt: Path, tmp_path: Path
) -> None:
    ckpt = torch.load(tiny_ckpt, map_location="cpu", weights_only=True)
    cfg = compose(
        [
            *tiny_overrides,
            "seed=7",
            "+trainer.max_steps=2",
            "+trainer.limit_val_batches=0",
            f"init.ckpt='{tiny_ckpt}'",
            "freeze=[encoders.image]",
        ]
    )
    module, _ = train(cfg, tmp_path / "frozen")
    for k, v in module.model.encoders["image"].state_dict().items():
        assert torch.equal(v, ckpt["state_dict"][f"model.{ENCODER}{k}"]), k


def test_init_names_the_missing_module(
    tiny_overrides: list[str], tiny_ckpt: Path, tmp_path: Path
) -> None:
    model = _model(tiny_overrides, tmp_path)
    with pytest.raises(ConfigError, match=r"init\.modules.*'necks'.*encoders\.image, neck"):
        init_modules(model, tiny_ckpt, ["necks"])
    ckpt = torch.load(tiny_ckpt, map_location="cpu", weights_only=True)
    ckpt["state_dict"] = {k: v for k, v in ckpt["state_dict"].items() if ".neck." not in f".{k}"}
    torch.save(ckpt, tiny_ckpt)
    with pytest.raises(ConfigError, match=r"tiny\.ckpt has no weights for 'neck'"):
        init_modules(model, tiny_ckpt, ["neck"])


def test_init_rejects_other_shapes_and_changes_nothing(
    tiny_overrides: list[str], tiny_ckpt: Path, tmp_path: Path
) -> None:
    model = _model([*tiny_overrides, "model.neck.out_channels=16"], tmp_path)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with pytest.raises(ConfigError, match=r"'neck'.*tiny\.ckpt.*(?s:.*)size mismatch"):
        init_modules(model, tiny_ckpt, ["encoders.image", "neck"])
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k]), k


def test_init_needs_averaged_weights_when_asked(
    tiny_overrides: list[str], tiny_ckpt: Path, tmp_path: Path
) -> None:
    with pytest.raises(ConfigError, match="no EMA weights"):
        init_modules(_model(tiny_overrides, tmp_path), tiny_ckpt, ["neck"], weights="ema")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (["init.ckpt=a.ckpt", "ckpt_path=b.ckpt"], r"init\.ckpt.*ckpt_path"),
        (["init.ckpt=a.ckpt", "init.weights=best"], r"init\.weights.*'best'.*auto, ema, raw"),
        (["init.ckpt=a.ckpt", "init.modules=neck"], r"init\.modules must be a list"),
        (["init.ckpt=a.ckpt", "init.modules=[]"], r"init\.modules is empty"),
        (["init.ckpt=a.ckpt"], r"init\.ckpt: checkpoint not found: a\.ckpt"),
    ],
)
def test_validate_rejects_a_wrong_init(
    tiny_overrides: list[str], overrides: list[str], message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        validate(compose([*tiny_overrides, *overrides]))


def test_several_modules_are_copied_and_frozen(
    tiny_overrides: list[str], tiny_ckpt: Path, tmp_path: Path
) -> None:
    ckpt = torch.load(tiny_ckpt, map_location="cpu", weights_only=True)["state_dict"]
    names = "[encoders.image,neck]"
    cfg = compose(
        [
            *tiny_overrides,
            "seed=7",
            "+trainer.max_steps=1",
            "+trainer.limit_val_batches=0",
            f"init.ckpt='{tiny_ckpt}'",
            f"init.modules={names}",
            f"freeze={names}",
        ]
    )
    module, _ = train(cfg, tmp_path / "both")
    for k, v in module.model.state_dict().items():
        if not k.startswith("tasks."):
            assert torch.equal(v, ckpt[f"model.{k}"]), k
    head = "tasks.distill_dinov3.summary_adaptor"
    weights = {k: v for k, v in module.model.state_dict().items() if k.startswith(head)}
    assert any(not torch.equal(v, ckpt[f"model.{k}"]) for k, v in weights.items())
    module.train()
    assert module.model.tasks.training
    frozen = (module.model.encoders["image"], module.model.neck)
    assert not any(m.training for part in frozen for m in part.modules())


def _nuscenes(split: str, name: str = "nuscenes") -> dict[str, Any]:
    data = {"name": name, "root": "x", "version": "v1.0-mini", "val_split": split, "val_scenes": 2}
    return {"seed": 0, "data": data}


def test_seen_validation_scenes_are_reported(caplog: pytest.LogCaptureFixture) -> None:
    warn_about_leaks([_nuscenes("last"), _nuscenes("last")], _nuscenes("last"))
    assert not caplog.text
    warn_about_leaks([_nuscenes("last"), _nuscenes("official")], _nuscenes("official"))
    assert "scene-0103, scene-0916" in caplog.text  # seen by the first of two runs
    caplog.clear()
    # An unknown dataset must neither stop the training nor hide the other runs.
    warn_about_leaks([_nuscenes("last", "renamed"), _nuscenes("last")], _nuscenes("official"))
    assert "'renamed'" in caplog.text
    assert "scene-0103" in caplog.text


def test_a_start_from_weights_checks_the_data_they_saw(
    tiny_overrides: list[str], tiny_ckpt: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = []
    monkeypatch.setattr(
        "omni_vision.cli.train.warn_about_leaks", lambda runs, cfg: seen.append((len(runs), cfg))
    )
    stop = ["+trainer.max_steps=1", "+trainer.limit_val_batches=0"]
    train(compose([*tiny_overrides, *stop, f"init.ckpt='{tiny_ckpt}'"]), tmp_path)
    assert [(n, cfg["data"]["name"]) for n, cfg in seen] == [(1, "synthetic")]


@pytest.mark.parametrize("change", ["missing in the checkpoint", "not in the model"])
def test_init_rejects_other_keys_and_changes_nothing(
    tiny_overrides: list[str], tiny_ckpt: Path, tmp_path: Path, change: str
) -> None:
    ckpt = torch.load(tiny_ckpt, map_location="cpu", weights_only=True)
    state = ckpt["state_dict"]
    key = next(k for k in state if k.startswith(f"model.{ENCODER}"))
    if change == "not in the model":
        state[f"model.{ENCODER}extra"] = torch.zeros(1)
    else:
        del state[key]
    torch.save(ckpt, tiny_ckpt)
    model = _model([*tiny_overrides, "seed=7"], tmp_path)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with pytest.raises(ConfigError, match=change):
        init_modules(model, tiny_ckpt, ["neck", "encoders.image"])
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k]), k


def test_init_ignores_modules_whose_name_only_starts_the_same(
    tiny_overrides: list[str], tiny_ckpt: Path, tmp_path: Path
) -> None:
    ckpt = torch.load(tiny_ckpt, map_location="cpu", weights_only=True)
    ckpt["state_dict"]["model.neck_extra.weight"] = torch.zeros(1)
    torch.save(ckpt, tiny_ckpt)
    init_modules(_model(tiny_overrides, tmp_path), tiny_ckpt, ["neck"])


@pytest.mark.parametrize(
    ("modules", "download"), [("[encoders.image]", False), ("[encoders]", False), ("[neck]", True)]
)
def test_only_a_replaced_encoder_skips_the_pretrained_download(
    tiny_overrides: list[str],
    tiny_ckpt: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    modules: str,
    download: bool,
) -> None:
    downloads: list[object] = []
    monkeypatch.setattr(
        "timm.models._builder.load_pretrained", lambda *a, **_: downloads.append(a[0])
    )
    _start(
        tiny_overrides,
        tmp_path / "init",
        "model.encoders.image.pretrained=true",
        f"init.ckpt='{tiny_ckpt}'",
        f"init.modules={modules}",
    )
    assert bool(downloads) is download


@pytest.mark.filterwarnings("ignore:The dirpath has changed:UserWarning")
def test_a_checkpoint_from_before_freeze_resumes(
    tiny_overrides: list[str], tiny_ckpt: Path, tmp_path: Path
) -> None:
    ckpt = torch.load(tiny_ckpt, map_location="cpu", weights_only=True)
    del ckpt["hyper_parameters"]["freeze"], ckpt["hyper_parameters"]["init"], ckpt["data_history"]
    torch.save(ckpt, tiny_ckpt)
    steps = ["+trainer.max_steps=2", "+trainer.limit_val_batches=0", f"ckpt_path='{tiny_ckpt}'"]
    assert train(compose([*tiny_overrides, *steps]), tmp_path / "on")[1].global_step == 2


def test_a_config_from_before_init_still_trains(tiny_overrides: list[str], tmp_path: Path) -> None:
    for i, init in enumerate(({}, {"init": None})):
        cfg = compose([*tiny_overrides, "+trainer.max_steps=1", "+trainer.limit_val_batches=0"])
        with open_dict(cfg):
            del cfg.init, cfg.freeze
            cfg.update(init)
        _, trainer = train(cfg, tmp_path / str(i))
        assert trainer.global_step == 1


@pytest.mark.filterwarnings("ignore:The dirpath has changed:UserWarning")
def test_checkpoints_remember_the_data_of_earlier_runs(
    tiny_overrides: list[str], tiny_ckpt: Path, tmp_path: Path
) -> None:
    def saved(name: str, *extra: str) -> Path:
        steps = ["+trainer.limit_val_batches=0", *extra]
        _, trainer = train(compose([*tiny_overrides, *steps]), tmp_path / name)
        path = tmp_path / f"{name}.ckpt"
        trainer.save_checkpoint(path)
        return path

    def counts(path: Path) -> list[int]:
        history = data_history(torch.load(path, map_location="cpu", weights_only=True))
        assert all(h["seed"] == 42 for h in history)
        return [h["data"]["num_train"] for h in history]

    assert counts(tiny_ckpt) == [16]
    second = saved("second", f"init.ckpt='{tiny_ckpt}'", "data.num_train=8", "+trainer.max_steps=1")
    third = saved("third", f"init.ckpt='{second}'", "data.num_train=12", "+trainer.max_steps=1")
    assert counts(third) == [16, 8, 12]
    resumed = saved("on", f"ckpt_path='{third}'", "data.num_train=12", "+trainer.max_steps=2")
    assert counts(resumed) == [16, 8, 12]
    # Resuming with other data does not hide what the weights have already seen.
    changed = saved("off", f"ckpt_path='{third}'", "data.num_train=16", "+trainer.max_steps=2")
    assert counts(changed) == [16, 8, 12, 16]


def test_the_record_has_the_seed_an_absolute_folder_and_no_secrets(
    tiny_overrides: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    plain = OmegaConf.to_container(
        compose([*tiny_overrides, "+data.root=images", "+data.token=hunter2", "seed=7"]),
        resolve=True,
    )
    monkeypatch.chdir(tmp_path)
    ckpt: dict[str, Any] = {"state_dict": {}}
    OmniLightningModule(cast(dict[str, Any], plain)).on_save_checkpoint(ckpt)
    (record,) = ckpt["data_history"]
    assert record["data"]["root"] == str(tmp_path / "images")
    assert record["seed"] == 7
    assert "hunter2" not in str(ckpt)
