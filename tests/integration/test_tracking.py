from pathlib import Path
from typing import Any

import mlflow
import pytest
import torch

from omni_vision.cli.train import train
from omni_vision.config import compose
from omni_vision.training.loggers import git_sha

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # MLflow writes its default artifact folder to the cwd
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")


def _mlflow_run(uri: str) -> tuple[Any, Any]:
    client = mlflow.MlflowClient(tracking_uri=uri)
    exp = client.get_experiment_by_name("omni_vision")
    assert exp is not None
    (run,) = client.search_runs([exp.experiment_id])
    return client, run


def _artifacts(client: Any, run_id: str, path: str | None = None) -> list[str]:
    out: list[str] = []
    for f in client.list_artifacts(run_id, path):
        out += _artifacts(client, run_id, f.path) if f.is_dir else [f.path]
    return out


def test_mlflow_run_has_config_sha_losses_ckpt_pca(  # TC37
    tiny_overrides: list[str], tmp_path: Path
) -> None:
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    cfg = compose(
        [
            *tiny_overrides,
            "logger=mlflow",
            f"logger.tracking_uri={uri}",
            "+logger.api_key=hunter2",
            "trainer.max_epochs=1",
            "run_name=tc37",
        ]
    )
    train(cfg, tmp_path / "out")
    client, run = _mlflow_run(uri)
    assert run.info.run_name == "tc37"
    assert run.info.status == "FINISHED"
    assert run.data.tags["git_sha"] == git_sha()
    assert run.data.tags["version.torch"] == torch.__version__
    assert run.data.params["tasks/distill_dinov3/weight"] == "1.0"
    history = client.get_metric_history(run.info.run_id, "train/loss")
    assert len({m.step for m in history}) == 4  # every step of 16 images / batch 4
    files = _artifacts(client, run.info.run_id)
    assert "config.yaml" in files
    assert "pca/epoch000-distill_dinov3.png" in files
    assert {Path(f).name for f in files} >= {"best.ckpt", "last.ckpt"}
    text = Path(client.download_artifacts(run.info.run_id, "config.yaml")).read_text()
    assert "hunter2" not in text + str(run.data.params)


def test_logger_none_writes_nothing(tiny_overrides: list[str], tmp_path: Path) -> None:  # TC39
    train(compose([*tiny_overrides, "trainer.max_epochs=1", "pca_images=0"]), tmp_path / "out")
    assert [p.name for p in tmp_path.iterdir()] == ["out"]
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["checkpoints"]  # local files only


# A resumed run writes to its own folder and tracks its own best checkpoint.
@pytest.mark.filterwarnings("ignore:The dirpath has changed:UserWarning")
def test_best_last_ckpt_saved_and_resume(tiny_overrides: list[str], tmp_path: Path) -> None:  # TC40
    _, first = train(compose([*tiny_overrides, "trainer.max_epochs=1"]), tmp_path / "a")
    ckpts = tmp_path / "a" / "checkpoints"
    assert sorted(p.name for p in ckpts.iterdir()) == ["best.ckpt", "last.ckpt"]
    cfg = compose([*tiny_overrides, "trainer.max_epochs=2", f"ckpt_path='{ckpts / 'last.ckpt'}'"])
    module, second = train(cfg, tmp_path / "b")
    assert second.global_step == 2 * first.global_step  # epoch 2 only, not from scratch
    assert second.current_epoch == 2
    before = torch.load(ckpts / "last.ckpt", weights_only=True)
    after = torch.load(tmp_path / "b" / "checkpoints" / "last.ckpt", weights_only=True)
    assert after["global_step"] == 2 * before["global_step"]
    assert module.trainer is second
