import copy
import logging
import os
import re
from pathlib import Path
from typing import Any

import pytest

from omni_vision.core.errors import ConfigError
from omni_vision.training import loggers
from omni_vision.training.loggers import build_logger, git_sha, log_run_info
from omni_vision.training.module import OmniLightningModule
from omni_vision.utils.redact import MASK, redact

WANDB = {"name": "wandb", "project": "p", "entity": None, "mode": "online"}


class _FakeWandb:
    def __init__(self, **kw: Any) -> None:
        self.kw, self.logged = kw, {}  # type: ignore[var-annotated]

    def log_hyperparams(self, params: dict[str, Any]) -> None:
        self.logged = params


@pytest.fixture
def wandb_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.setattr(loggers, "WandbLogger", _FakeWandb)
    monkeypatch.setenv("WANDB_MODE", "online")  # restored after the test
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    return monkeypatch


def test_wandb_without_key_forces_offline(  # TC38
    wandb_env: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        logger: Any = build_logger(WANDB, tmp_path, "run")
    assert logger.kw["offline"] is True
    assert os.environ["WANDB_MODE"] == "offline"
    assert "runs offline" in caplog.text


def test_wandb_with_key_is_online_and_logs_redacted_config(
    wandb_env: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wandb_env.setenv("WANDB_API_KEY", "k")
    logger: Any = build_logger(WANDB, tmp_path, "run")
    assert (logger.kw["offline"], logger.kw["name"]) == (False, "run")
    log_run_info(logger, {"hf_token": "abc", "seed": 1})
    assert logger.logged["hf_token"] == MASK
    assert logger.logged["run_info"]["git_sha"] == git_sha()


def test_wandb_not_installed_says_how_to_install(
    wandb_env: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def missing(**_: Any) -> None:
        raise ModuleNotFoundError("wandb")

    wandb_env.setattr(loggers, "WandbLogger", missing)
    with pytest.raises(ConfigError, match="--extra wandb"):
        build_logger(WANDB, tmp_path, "run")


def test_unknown_logger_lists_choices(tmp_path: Path) -> None:
    assert build_logger({"name": "none"}, tmp_path, "run") is False
    with pytest.raises(ConfigError, match="mlflow, none, wandb"):
        build_logger({"name": "tensorboard"}, tmp_path, "run")


def test_config_snapshot_redacts_token_and_key_fields() -> None:  # TC56
    cfg = {
        "HF_TOKEN": "t1",
        "a": [{"api_key": "t2", "keep": 3}],
        "client_secret": "t3",
        "db_password": "t4",
        "token": None,
        "uri": "https://user:t5@mlflow.example/path",
        "sqlite": "sqlite:///mlflow.db",
    }
    original = copy.deepcopy(cfg)
    out = redact(cfg)
    assert not re.search(r"t\d", str(out))
    assert out["a"][0]["keep"] == 3
    assert out["token"] is None
    assert out["uri"] == "https://***@mlflow.example/path"
    assert out["sqlite"] == cfg["sqlite"]
    assert cfg == original


def test_module_hparams_are_redacted_and_not_sent_by_lightning(tiny_overrides: list[str]) -> None:
    from omni_vision.cli.train import resolve_run_config
    from omni_vision.config import compose

    plain, _ = resolve_run_config(compose([*tiny_overrides, "+logger.api_key=hunter2"]))
    m = OmniLightningModule(plain)
    assert m.hparams["logger"]["api_key"] == "***"
    assert m._log_hyperparams is False


def test_git_sha_outside_a_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    assert re.fullmatch(r"[0-9a-f]{40}(-dirty)?", git_sha())
    monkeypatch.setattr("shutil.which", lambda _: None)
    assert git_sha() == "unknown"


def test_runs_of_a_pipeline_share_a_tag(wandb_env: pytest.MonkeyPatch, tmp_path: Path) -> None:
    logger: Any = build_logger(WANDB, tmp_path, run_name="r")
    log_run_info(logger, {})
    assert "pipeline" not in logger.logged["run_info"]
    wandb_env.setenv(loggers.PIPELINE_ID, "abc")
    log_run_info(logger, {})
    assert logger.logged["run_info"]["pipeline"] == "abc"


def test_numbers_are_not_secrets() -> None:
    cfg = {
        "num_tokens": 4,
        "pad_token_id": 0,
        "keyframes": [-1, -4],
        "key_dim": 0.5,
        "use_keys": True,
    }
    assert redact(cfg) == cfg
    assert redact({"tokens": ["a", 1], "key": "5", "auth": {"a": 1}}) == dict.fromkeys(
        ("tokens", "key", "auth"), MASK
    )


@pytest.mark.parametrize(
    "name",
    [
        "api_key",
        "password",
        "hf_token",
        "api_keys",
        "access_key_id",
        "apiKeyV2",
        "secret_key_1",
        "private_key_id",
        "auth",
        "access_token_id",
    ],
)
@pytest.mark.parametrize("value", [12345, [123, 4]])
def test_numeric_secrets_are_masked(name: str, value: Any) -> None:
    assert redact({name: value}) == {name: MASK}
