"""Running a pipeline: stage order, checkpoint hand-over and failures."""

import signal
import subprocess
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf, open_dict

from omni_vision.config import compose
from omni_vision.core.errors import StageFailedError
from omni_vision.pipeline.plan import load_plan
from omni_vision.pipeline.runner import run_pipeline, run_stage, stage_command
from tests.unit.test_pipeline import _cfg


class FakeRunner:
    """Records the commands; a stage "trains" by writing its checkpoints."""

    def __init__(self, fail: str = "", write: bool = True) -> None:
        self.commands: dict[str, list[str]] = {}
        self.fail, self.write = fail, write

    def __call__(self, command: list[str], out_dir: Path) -> int:
        self.commands[out_dir.name] = command
        if out_dir.name == self.fail:
            return 3
        if self.write:
            (out_dir / "checkpoints").mkdir(parents=True)
            for name in ("best", "last"):
                (out_dir / "checkpoints" / f"{name}.ckpt").touch()
        return 0


def test_stages_run_in_dependency_order_with_quoted_overrides(tmp_path: Path) -> None:  # TC2
    out = tmp_path / "it's a=run"  # needs quoting in Hydra
    cfg = _cfg("stages.second.freeze=[encoders.image]")
    with open_dict(cfg):  # list the dependent stage first
        cfg.stages = {"second": cfg.stages.second, "backbone": cfg.stages.backbone}
    runner = FakeRunner()
    done = run_pipeline(load_plan(cfg), out, runner)
    assert list(runner.commands) == ["backbone", "second"] == list(done)
    first, second = runner.commands.values()
    assert first[:3] == [sys.executable, "-m", "omni_vision.cli.train"]
    assert not any(a.startswith("init.") for a in first)
    stage = compose([a for a in second[3:] if not a.startswith("hydra.")])
    assert OmegaConf.to_container(stage.init) == {
        "ckpt": str(out / "backbone/checkpoints/best.ckpt"),
        "weights": "auto",
        "modules": ["encoders.image"],
    }
    assert stage.freeze == ["encoders.image"]
    assert stage.model.neck.out_channels == 64
    assert stage.data.name == "synthetic"  # from `common`
    assert done["second"] == out / "second/checkpoints/best.ckpt"


def test_the_chosen_checkpoint_is_handed_over(tmp_path: Path) -> None:
    runner = FakeRunner()
    run_pipeline(
        load_plan(_cfg("stages.second.init.ckpt=last", "stages.second.init.weights=raw")),
        tmp_path,
        runner,
    )
    assert any(a.endswith("backbone/checkpoints/last.ckpt'") for a in runner.commands["second"])
    assert "init.weights=raw" in runner.commands["second"]


def test_existing_ckpt_skips_stage(tiny_ckpt: Path, tmp_path: Path) -> None:  # TC7
    runner = FakeRunner()
    plan = load_plan(_cfg(f"stages.backbone.ckpt='{tiny_ckpt}'"))
    done = run_pipeline(plan, tmp_path, runner)
    assert list(runner.commands) == ["second"]
    assert f"init.ckpt='{tiny_ckpt}'" in runner.commands["second"]
    assert done["backbone"] == tiny_ckpt


def test_failed_stage_stops_pipeline_and_is_named(tmp_path: Path) -> None:  # TC10
    runner = FakeRunner(fail="backbone")
    with pytest.raises(StageFailedError, match=r"stage 'backbone' failed with exit code 3"):
        run_pipeline(load_plan(_cfg()), tmp_path, runner)
    assert list(runner.commands) == ["backbone"]
    with pytest.raises(StageFailedError, match=r"'backbone' .*best\.ckpt"):
        run_pipeline(load_plan(_cfg()), tmp_path, FakeRunner(write=False))


def test_run_stage_returns_the_exit_code_and_needs_no_shell(tmp_path: Path) -> None:
    code = "import sys; sys.exit(0 if sys.argv[1] == '$(exit 1); *' else 5)"
    assert run_stage([sys.executable, "-c", code, "$(exit 1); *"], tmp_path) == 0
    assert run_stage([sys.executable, "-c", code, "x"], tmp_path) == 5
    code = "import os, sys; sys.exit(int(os.environ['CODE']))"
    assert run_stage([sys.executable, "-c", code], tmp_path, env={"CODE": "7"}) == 7


def test_ctrl_c_stops_the_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[subprocess.Popen[bytes]] = []

    class Interrupted(subprocess.Popen):  # type: ignore[type-arg]
        def wait(self, timeout: float | None = None) -> int:
            if not started:
                started.append(self)
                raise KeyboardInterrupt
            return super().wait(0.2 if timeout else None)

    monkeypatch.setattr(subprocess, "Popen", Interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_stage([sys.executable, "-c", "import time; time.sleep(60)"], tmp_path)
    assert started[0].returncode == -signal.SIGTERM  # not killed: it could clean up


def test_command_values_survive_hydra(tmp_path: Path) -> None:
    plan = load_plan(_cfg())
    for name in ("a,b [c] {d} \\'e' $f=1.ckpt", "ends with \\", "\\\\'"):
        command = stage_command(plan[1], tmp_path / "x", tmp_path / name)
        cfg = compose([a for a in command[3:] if not a.startswith("hydra.")])
        assert cfg.init.ckpt == str(tmp_path / name)
