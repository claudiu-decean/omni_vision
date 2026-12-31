"""The real pipeline command with two tiny stages."""

import contextlib
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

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


@pytest.mark.integration
@pytest.mark.parametrize(("number", "code"), [(signal.SIGINT, 130), (signal.SIGTERM, 143)])
def test_stopping_the_pipeline_leaves_no_training_behind(
    tmp_path: Path, number: signal.Signals, code: int
) -> None:
    long = "stages.backbone.overrides=['trainer.max_epochs=100000']"
    with (tmp_path / "log").open("w") as log:
        process = subprocess.Popen(  # noqa: S603 - fixed argv, our own module
            [*COMMAND, f"hydra.run.dir='{tmp_path / 'run'}'", long],
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        try:
            started = tmp_path / "run/backbone/checkpoints/last.ckpt"
            _wait_until(started.exists)
            if number == signal.SIGINT:  # a terminal sends Ctrl-C to the stage too
                os.killpg(process.pid, number)
            else:
                process.send_signal(number)
            assert process.wait(timeout=25) == code
            with pytest.raises(ProcessLookupError):  # nothing is left in the process group
                os.killpg(process.pid, 0)
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
    text = (tmp_path / "log").read_text()
    assert "stopped during stage 'backbone'" in text
    assert not (tmp_path / "run" / "second").exists()
