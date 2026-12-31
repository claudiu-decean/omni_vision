"""The real pipeline command with two tiny stages."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch


def _run(out: Path, *overrides: str) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-m", "omni_vision.cli.pipeline", "pipeline=tiny"]
    return subprocess.run(  # noqa: S603 - fixed argv, our own module
        [*command, f"hydra.run.dir='{out}'", *overrides],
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
