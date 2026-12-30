import logging
from pathlib import Path
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf

from omni_vision.config import compose
from omni_vision.core.errors import AcceleratorUnavailableError
from omni_vision.utils import device as dev
from omni_vision.utils.device import DeviceChoice, apply_env, resolve_device, trainer_kwargs

MPS_FALLBACK = "PYTORCH_ENABLE_MPS_FALLBACK"


@pytest.fixture
def machine(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Set which accelerators the 'machine' has."""

    def set_machine(*, cuda: bool, mps: bool) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)

    return set_machine


def _trainer(name: str, *overrides: str) -> dict[str, Any]:
    cfg = compose([f"trainer={name}", *overrides])
    plain = OmegaConf.to_container(cfg.trainer, resolve=True)
    assert isinstance(plain, dict)
    return plain  # type: ignore[return-value]


@pytest.mark.parametrize(
    ("name", "lightning_accel", "precision"),
    [("cpu", "cpu", "32-true"), ("mps", "mps", "32-true"), ("cuda", "gpu", "bf16-mixed")],
)
def test_trainer_cfg_maps_accelerator_and_precision(
    machine: Any, name: str, lightning_accel: str, precision: str
) -> None:  # TC22
    machine(cuda=True, mps=True)
    cfg = _trainer(name)
    choice = resolve_device(cfg)
    assert choice.accelerator == name
    kw = trainer_kwargs(cfg, choice)
    assert kw["accelerator"] == lightning_accel
    assert kw["precision"] == precision
    assert not {"batch_size", "compile", "env"} & set(kw)


def test_explicit_precision_override_is_kept(machine: Any) -> None:
    machine(cuda=True, mps=False)
    assert resolve_device(_trainer("cuda", "trainer.precision=16-mixed")).precision == "16-mixed"


def test_mixed_precision_on_mps_warns(machine: Any, caplog: pytest.LogCaptureFixture) -> None:
    machine(cuda=False, mps=True)
    for precision in ("16-mixed", "bf16-mixed"):
        caplog.clear()
        choice = resolve_device(_trainer("mps", f"trainer.precision={precision}"))
        assert choice.precision == precision  # still the user's choice
        assert "NaN" in caplog.text
        assert "32-true" in caplog.text
    caplog.clear()
    resolve_device(_trainer("mps"))
    assert "NaN" not in caplog.text


def test_mps_trainer_sets_mps_fallback_env(machine: Any) -> None:  # TC23
    machine(cuda=False, mps=True)
    choice = resolve_device(_trainer("mps"))
    assert choice.env == {MPS_FALLBACK: "1"}
    environ: dict[str, str] = {}
    apply_env(choice.env, environ=environ)
    assert environ[MPS_FALLBACK] == "1"
    # auto picking MPS gets the same env
    assert resolve_device(_trainer("auto")).env == {MPS_FALLBACK: "1"}


def test_mps_fallback_set_after_torch_loaded_warns(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="omni_vision.device")
    apply_env({MPS_FALLBACK: "1"}, environ={})
    assert "export PYTORCH_ENABLE_MPS_FALLBACK=1" in caplog.text
    caplog.clear()
    apply_env({MPS_FALLBACK: "1"}, environ={MPS_FALLBACK: "1"})
    assert caplog.text == ""


@pytest.mark.parametrize(("name", "missing"), [("mps", "MPS"), ("cuda", "CUDA")])
def test_unavailable_accelerator_fails_fast(machine: Any, name: str, missing: str) -> None:  # TC24
    machine(cuda=False, mps=False)
    with pytest.raises(AcceleratorUnavailableError) as exc:
        resolve_device(_trainer(name))
    msg = str(exc.value)
    assert missing in msg
    assert "trainer=cpu" in msg


def test_unavailable_accelerator_fails_before_model_is_built(
    machine: Any, monkeypatch: pytest.MonkeyPatch, tiny_overrides: list[str], tmp_path: Path
) -> None:  # TC24 through the CLI entry point
    from omni_vision.cli import train as train_cli

    def no_model(*_: Any, **__: Any) -> None:
        raise AssertionError("model built before the device check")

    machine(cuda=False, mps=False)
    monkeypatch.setattr(train_cli, "OmniLightningModule", no_model)
    cfg = compose([*tiny_overrides, "trainer=mps"])
    with pytest.raises(AcceleratorUnavailableError):
        train_cli.train(cfg, out_dir=tmp_path)


@pytest.mark.parametrize(
    ("cuda", "mps", "picked", "precision", "batch"),
    [
        (True, True, "cuda", "bf16-mixed", 64),
        (False, True, "mps", "32-true", 16),
        (False, False, "cpu", "32-true", 8),
    ],
)
def test_auto_prefers_cuda_then_mps_then_cpu_and_logs(
    machine: Any,
    caplog: pytest.LogCaptureFixture,
    cuda: bool,
    mps: bool,
    picked: str,
    precision: str,
    batch: int,
) -> None:  # TC25
    machine(cuda=cuda, mps=mps)
    caplog.set_level(logging.INFO, logger="omni_vision.device")
    choice = resolve_device(_trainer("auto"))
    assert choice == DeviceChoice(
        accelerator=picked,
        precision=precision,
        batch_size=batch,
        env=dev.DEFAULT_ENV.get(picked, {}),
        compile=False,
    )
    assert f"trainer=auto picked {picked}" in caplog.text


def test_unknown_accelerator_rejected() -> None:
    from omni_vision.core.errors import ConfigError

    with pytest.raises(ConfigError, match="tpu"):
        resolve_device({"accelerator": "tpu", "precision": "32-true", "batch_size": 1})


def test_auto_batch_size_flows_into_interpolated_data_batch_size(
    machine: Any, tiny_overrides: list[str]
) -> None:
    from omni_vision.cli.train import resolve_run_config

    machine(cuda=True, mps=False)
    cfg = compose([*tiny_overrides, "trainer=auto", "data.batch_size=${trainer.batch_size}"])
    plain, choice = resolve_run_config(cfg)
    assert choice.accelerator == "cuda"
    assert plain["trainer"]["batch_size"] == 64
    assert plain["data"]["batch_size"] == 64
    assert plain["trainer"]["precision"] == "bf16-mixed"


def test_compile_flag_compiles_student_in_place(tiny_overrides: list[str]) -> None:
    from omni_vision.utils.device import maybe_compile

    calls: list[str] = []

    class Fake(torch.nn.Module):
        def compile(self, *_: Any, **__: Any) -> None:
            calls.append("compiled")

    maybe_compile(Fake(), enabled=False)
    assert calls == []
    maybe_compile(Fake(), enabled=True)
    assert calls == ["compiled"]
