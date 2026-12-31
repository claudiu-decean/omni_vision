"""The real pipeline command with two tiny stages."""

import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import mlflow
import pytest
import torch

COMMAND = [sys.executable, "-m", "omni_vision.cli.pipeline", "pipeline=tiny"]


def _wait_until(done: Callable[[], bool], seconds: float = 60) -> None:
    end = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.1)


def _run(out: Path, *overrides: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - fixed argv, our own module
        [*COMMAND, f"hydra.run.dir='{out}'", *overrides],
        capture_output=True,
        text=True,
        check=False,
        cwd=out.parent,  # MLflow writes its artifacts there
    )


@pytest.mark.integration
def test_pipeline_two_stages_detector_starts_from_backbone_weights(tmp_path: Path) -> None:  # TC1
    out = tmp_path / "run"
    proc = _run(out, "stages.second.freeze=[encoders.image]")
    assert proc.returncode == 0, proc.stderr
    first, second = (
        torch.load(out / stage / "checkpoints" / "best.ckpt", weights_only=True)
        for stage in ("backbone", "second")
    )
    encoder = [k for k in first["state_dict"] if k.startswith("model.encoders.image.")]
    assert encoder
    for k in encoder:  # frozen, so still exactly the weights it started from
        assert torch.equal(second["state_dict"][k], first["state_dict"][k]), k
    assert second["hyper_parameters"]["init"]["ckpt"] == str(out / "backbone/checkpoints/best.ckpt")
    assert (out / "second" / ".hydra" / "overrides.yaml").is_file()


@pytest.mark.integration
def test_pipeline_exits_with_an_error_before_or_after_a_stage(tmp_path: Path) -> None:
    proc = _run(tmp_path / "plan", "stages.second.freeze=[nek]")
    assert proc.returncode == 1
    assert "stages.second.freeze: the model has no module 'nek'" in proc.stdout + proc.stderr
    assert "Traceback" not in proc.stderr
    assert not (tmp_path / "plan" / "backbone").exists()

    proc = _run(tmp_path / "stage", "stages.backbone.overrides=['optim.lr=nan']")
    assert proc.returncode == 1
    assert "stage 'backbone' failed with exit code 1" in proc.stdout + proc.stderr
    assert not (tmp_path / "stage" / "second").exists()


def _training(folder: Path) -> list[int]:
    """Training processes that write to ``folder``."""
    pgrep = shutil.which("pgrep")
    assert pgrep
    found = subprocess.run(  # noqa: S603 - fixed argv
        [pgrep, "-f", f"cli.train.*{re.escape(str(folder))}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return [int(pid) for pid in found.stdout.split()]


@contextlib.contextmanager
def _long_run(
    tmp_path: Path, *overrides: str, stage: str = "backbone"
) -> Iterator[subprocess.Popen[bytes]]:
    """A pipeline that is training ``stage`` and would not end by itself."""
    settings = ",".join(f"'{o}'" for o in ("trainer.max_epochs=100000", *overrides))
    long = f"stages.{stage}.overrides=[{settings}]"
    with (tmp_path / "log").open("w") as log:
        process = subprocess.Popen(  # noqa: S603 - fixed argv, our own module
            [*COMMAND, f"hydra.run.dir='{tmp_path / 'run'}'", long], stdout=log, stderr=log
        )
        try:
            saved = tmp_path / "run" / stage / "checkpoints/last.ckpt"
            _wait_until(lambda: saved.exists() or process.poll() is not None)
            assert process.poll() is None, (tmp_path / "log").read_text()
            yield process
        finally:
            process.kill()
            process.wait()
            for pid in _training(tmp_path):
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("number", "devices"),
    [(signal.SIGINT, 1), (signal.SIGTERM, 1), (signal.SIGHUP, 1), (signal.SIGTERM, 2)],
)
def test_stopping_the_pipeline_leaves_no_training_behind(
    tmp_path: Path, number: signal.Signals, devices: int
) -> None:
    ddp = ["trainer.devices=2", "trainer.strategy=ddp"] if devices == 2 else []
    with _long_run(tmp_path, *ddp) as process:
        assert len(_training(tmp_path)) == devices
        process.send_signal(number)
        assert process.wait(timeout=25) == 128 + number
        _wait_until(lambda: not _training(tmp_path), seconds=5)
    assert "stopped during stage 'backbone'" in (tmp_path / "log").read_text()
    assert not (tmp_path / "run" / "second").exists()


@pytest.mark.integration
def test_a_stage_that_is_stopped_does_not_count_as_finished(tmp_path: Path) -> None:
    with _long_run(tmp_path) as process:
        (stage,) = _training(tmp_path)
        os.kill(stage, signal.SIGTERM)
        assert process.wait(timeout=25) == 1
    assert "stage 'backbone' failed with exit code 143" in (tmp_path / "log").read_text()
    assert not (tmp_path / "run" / "second").exists()


def _resume(run: Path, *overrides: str) -> subprocess.CompletedProcess[str]:
    """The pipeline itself comes from the folder; changing a stage needs ``pipeline=<name>``."""
    return subprocess.run(  # noqa: S603 - fixed argv, our own module
        [*COMMAND[:-1], f"resume='{run}'", f"hydra.run.dir='{run.parent / 'log2'}'", *overrides],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.integration
def test_resume_skips_finished_and_continues_from_last(tmp_path: Path) -> None:  # TC8
    run, neck = tmp_path / "run", "model.neck.out_channels=64"
    with _long_run(tmp_path, neck, stage="second") as process:
        process.kill()  # the pipeline cannot stop its stage, which keeps training
        process.wait(timeout=25)
        proc = _resume(run)
        assert proc.returncode == 1
        assert "still running" in proc.stdout + proc.stderr
        proc = _run(run, "stages.second.overrides=[]")  # Hydra replaces .hydra/overrides.yaml
        assert "still running" in proc.stdout + proc.stderr
        (stage,) = _training(tmp_path)
        os.kill(stage, signal.SIGTERM)
        _wait_until(lambda: not _training(tmp_path), seconds=25)
    backbone = (run / "backbone/checkpoints/best.ckpt").stat().st_mtime_ns
    last = run / "second/checkpoints/last.ckpt"
    before = torch.load(last, weights_only=True)
    epochs = before["epoch"] + 3
    change = f"stages.second.overrides=['{neck}','trainer.max_epochs={epochs}']"
    proc = _resume(run, "pipeline=tiny", change)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (run / "backbone/checkpoints/best.ckpt").stat().st_mtime_ns == backbone
    after = torch.load(last, weights_only=True)
    steps = before["global_step"] // (before["epoch"] + 1)
    assert after["epoch"] == epochs - 1
    assert after["global_step"] == epochs * steps  # counted on, and not from zero
    assert sorted(p.name for p in last.parent.iterdir()) == ["best.ckpt", "last.ckpt"]

    proc = _resume(run)  # with the changes of the resume before it
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "stage 'second' (2/2) is skipped: it is finished" in proc.stdout + proc.stderr


@pytest.mark.integration
def test_pipeline_state_file_and_shared_run_tag(tmp_path: Path) -> None:  # TC52
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    track = f"'logger=mlflow','logger.tracking_uri=\\'{uri}\\'','logger.log_model=false'"
    proc = _run(
        tmp_path / "run",
        f"stages.backbone.overrides=[{track}]",
        f"stages.second.overrides=[{track}]",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    state = json.loads((tmp_path / "run/pipeline.json").read_text())
    assert [s["status"] for s in state["stages"].values()] == ["finished", "finished"]
    client = mlflow.MlflowClient(tracking_uri=uri)
    ids = [e.experiment_id for e in client.search_experiments()]
    assert [r.data.tags["pipeline"] for r in client.search_runs(ids)] == [state["id"]] * 2
