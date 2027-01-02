"""``freeze``: named modules get no gradients, stay in eval mode and leave the optimizer."""

from pathlib import Path
from typing import Any

import lightning as pl
import pytest
import torch
from omegaconf import OmegaConf

from omni_vision.cli.train import train
from omni_vision.config import compose, validate
from omni_vision.core.errors import ConfigError
from omni_vision.training.module import OmniLightningModule

ENCODER = "encoders.image."
RESNET = "model.encoders.image.model_name=resnet18"


def _module(overrides: list[str], *extra: str) -> OmniLightningModule:
    plain: Any = OmegaConf.to_container(compose([*overrides, *extra]), resolve=True)
    return OmniLightningModule(plain)


def _changed(
    overrides: list[str], out_dir: Path, *extra: str
) -> tuple[OmniLightningModule, set[str]]:
    """Train three steps with validation in between; return the entries that changed."""
    before: dict[str, torch.Tensor] = {}

    class Start(pl.Callback):
        def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
            assert isinstance(pl_module, OmniLightningModule)
            before.update({k: v.clone() for k, v in pl_module.model.state_dict().items()})

    steps = ["+trainer.max_steps=3", "+trainer.val_check_interval=1"]
    module, _ = train(compose([*overrides, *steps, *extra]), out_dir, [Start()])
    after = module.model.state_dict()
    return module, {k for k, v in after.items() if not torch.equal(v, before[k])}


def test_frozen_encoder_unchanged_no_grad_eval_mode(
    tiny_overrides: list[str], tmp_path: Path
) -> None:  # TC3
    module, changed = _changed(tiny_overrides, tmp_path, "freeze=[encoders.image]")
    encoder = module.model.encoders["image"]
    assert not {k for k in changed if k.startswith(ENCODER)}
    assert any(k.startswith("neck.") for k in changed)
    assert any(k.startswith("tasks.") for k in changed)
    assert all(p.grad is None and not p.requires_grad for p in encoder.parameters())
    module.train()
    assert module.model.neck.training
    assert not any(m.training for m in encoder.modules())
    # No graph is recorded, so the activations of a frozen encoder are not kept in memory.
    assert all(f.grad_fn is None for f in encoder(torch.rand(1, 3, 64, 128)))


def test_frozen_batchnorm_and_droppath_stay_fixed(
    tiny_overrides: list[str], tmp_path: Path
) -> None:  # TC4
    _, changed = _changed(tiny_overrides, tmp_path / "off", RESNET)
    assert any("running_mean" in k for k in changed)  # the statistics do move when not frozen
    _, changed = _changed(tiny_overrides, tmp_path / "on", RESNET, "freeze=[encoders.image]")
    assert not {k for k in changed if k.startswith(ENCODER)}

    drop = "model.encoders.image.drop_path_rate=0.9"
    x = torch.rand(2, 3, 64, 128)
    free = _module(tiny_overrides, drop).train().model.encoders["image"]
    assert not torch.equal(free(x)[-1], free(x)[-1])
    frozen = _module(tiny_overrides, drop, "freeze=[encoders.image]").train().model
    assert torch.equal(frozen.encoders["image"](x)[-1], frozen.encoders["image"](x)[-1])


def test_unfrozen_encoder_trains_with_backbone_lr(
    tiny_overrides: list[str], tmp_path: Path
) -> None:  # TC5
    module, changed = _changed(tiny_overrides, tmp_path, "freeze=[]", "optim.backbone_lr=3e-5")
    assert any(k.startswith(ENCODER) for k in changed)
    backbone = module.param_groups()[0]
    assert (backbone["name"], backbone["lr"]) == ("backbone", 3e-5)
    assert len(backbone["params"]) == len(list(module.model.encoders["image"].parameters()))


def test_frozen_parameters_are_left_out_of_the_optimizer(tiny_overrides: list[str]) -> None:
    module = _module(tiny_overrides, "freeze=[encoders.image]")
    optimizer = module.build_optimizer(total_steps=10)["optimizer"]
    assert [g["name"] for g in optimizer.param_groups] == ["heads"]
    trained = {id(p) for g in optimizer.param_groups for p in g["params"]}
    assert not trained & {id(p) for p in module.model.encoders["image"].parameters()}


def test_gradients_pass_through_a_frozen_neck(tiny_overrides: list[str], tmp_path: Path) -> None:
    _, changed = _changed(tiny_overrides, tmp_path, "freeze=[neck]")
    assert not {k for k in changed if k.startswith("neck.")}
    assert any(k.startswith(ENCODER) for k in changed)


def test_unknown_module_lists_the_available_ones(tiny_overrides: list[str]) -> None:
    with pytest.raises(ConfigError, match=r"freeze.*'encoders\.img'.*encoders\.image, neck"):
        _module(tiny_overrides, "freeze=[encoders.img]")


def test_freezing_everything_is_rejected(tiny_overrides: list[str]) -> None:
    module = _module(tiny_overrides, "freeze=[encoders,neck,tasks]")
    with pytest.raises(ConfigError, match="nothing to train"):
        module.build_optimizer(total_steps=10)


def test_freeze_must_be_a_list(tiny_overrides: list[str]) -> None:
    with pytest.raises(ConfigError, match=r"freeze must be a list.*\[encoders\.image\]"):
        validate(compose([*tiny_overrides, "freeze=encoders.image"]))


@pytest.mark.parametrize("value", ["false", "0", "''"])
def test_only_null_means_nothing_frozen(tiny_overrides: list[str], value: str) -> None:
    validate(compose([*tiny_overrides, "freeze=null"]))
    with pytest.raises(ConfigError, match="freeze must be a list"):
        validate(compose([*tiny_overrides, f"freeze={value}"]))


def test_the_whole_model_is_not_a_module_name(tiny_overrides: list[str]) -> None:
    with pytest.raises(ConfigError, match="no module ''"):
        _module(tiny_overrides, "freeze=['']")


@pytest.mark.filterwarnings("ignore:The dirpath has changed:UserWarning")
def test_resume_needs_the_same_frozen_modules(tiny_overrides: list[str], tmp_path: Path) -> None:
    """Optimizer state is matched by position, so it could land on another module's weights."""
    names = ["tasks.distill_dinov3", "neck"]
    once = ["+trainer.max_steps=1", "+trainer.limit_val_batches=0"]
    first = compose([*tiny_overrides, *once, f"freeze=[{','.join(names)}]"])
    _, trainer = train(first, tmp_path / "first")
    path = tmp_path / "first.ckpt"
    trainer.save_checkpoint(path)

    def resume(freeze: str) -> pl.Trainer:
        steps = ["+trainer.max_steps=2", f"ckpt_path='{path}'", f"freeze={freeze}"]
        steps.append("+trainer.limit_val_batches=0")
        return train(compose([*tiny_overrides, *steps]), tmp_path / "second")[1]

    with pytest.raises(ConfigError, match=r"freeze=\[neck, tasks\.distill_dinov3\].*init\.ckpt"):
        resume("[tasks.distill_siglip2,neck]")
    assert resume("[neck,tasks.distill_dinov3]").global_step == 2  # the order does not matter


def test_invalidate_frozen_cache_clears_fp16_copy_and_keeps_state_dict_fp32(
    tiny_overrides: list[str],
) -> None:
    model = _module(tiny_overrides, "freeze=[encoders.image]").model
    before = set(model.state_dict())
    model._fp16_encoder = (torch.device("cpu"), model.encoders["image"])
    assert set(model.state_dict()) == before
    assert all(
        v.dtype == torch.float32
        for k, v in model.state_dict().items()
        if k.startswith(ENCODER) and v.is_floating_point()
    )
    model.invalidate_frozen_cache()
    assert model._fp16_encoder is None


def test_frozen_fp16_cache_cleared_by_lifecycle_hooks_and_opt_in(
    tiny_overrides: list[str],
) -> None:
    model = _module(tiny_overrides, "freeze=[encoders.image]").model
    assert not model._frozen_encoder_fp16
    model.set_frozen_encoder_fp16(True)
    assert model._frozen_encoder_fp16

    model._fp16_encoder = (torch.device("cpu"), model.encoders["image"])
    model.set_frozen_encoder_fp16(False)
    assert model._fp16_encoder is None

    model.set_frozen_encoder_fp16(True)
    model._fp16_encoder = (torch.device("cpu"), model.encoders["image"])
    model.to("cpu")  # calls _apply
    assert model._fp16_encoder is None

    model._fp16_encoder = (torch.device("cpu"), model.encoders["image"])
    model.freeze(["encoders.image"])
    assert model._fp16_encoder is None

    model._fp16_encoder = (torch.device("cpu"), model.encoders["image"])
    model.load_state_dict(model.state_dict())  # calls _load_from_state_dict
    assert model._fp16_encoder is None


def test_bevformer_v2_and_base_defaults() -> None:
    small = compose(["experiment=bevformer_v2"])
    assert (
        small.data.batch_size,
        small.data.val_batch_size,
        small.data.num_workers,
        small.trainer.accumulate_grad_batches,
        small.frozen_encoder_fp16,
    ) == (2, 4, 2, 4, True)

    base = compose(["experiment=bevformer_v2_base"])
    assert (
        base.data.batch_size,
        base.data.val_batch_size,
        base.data.num_workers,
        base.trainer.accumulate_grad_batches,
        base.frozen_encoder_fp16,
    ) == (1, 1, 4, 8, True)
