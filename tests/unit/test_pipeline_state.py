"""What a pipeline remembers, and what it does with that when it is resumed."""

import json
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from omni_vision.core.errors import ConfigError, StageFailedError
from omni_vision.pipeline.plan import Stage, load_plan
from omni_vision.pipeline.runner import run_pipeline, run_stage
from omni_vision.pipeline.state import STATE, PipelineState, lock, saved_config
from tests.unit.test_pipeline import _cfg
from tests.unit.test_pipeline_runner import FakeRunner


class StoppedRunner(FakeRunner):
    """Is interrupted during the stage ``fail``, after it has saved checkpoints."""

    def __call__(self, command: list[str], out_dir: Path) -> int:
        super().__call__(command, out_dir)
        if out_dir.name == self.fail:
            raise SystemExit(143)
        return 0


def _resume(out: Path, *overrides: str, runner: FakeRunner | None = None) -> FakeRunner:
    runner = runner or FakeRunner()
    run_pipeline(load_plan(_cfg(*overrides)), out, runner, PipelineState.load(out))
    return runner


def _read(out: Path) -> dict[str, Any]:
    state: dict[str, Any] = json.loads((out / STATE).read_text())
    return state


@pytest.fixture
def stopped(tmp_path: Path) -> Path:
    """The folder of a pipeline that was stopped during its second stage."""
    with pytest.raises(SystemExit):
        run_pipeline(load_plan(_cfg()), tmp_path, StoppedRunner(fail="second"))
    return tmp_path


def _statuses(out: Path) -> list[str]:
    return [s["status"] for s in _read(out)["stages"].values()]


def test_the_state_follows_the_stages(tmp_path: Path) -> None:
    seen = []

    class Watching(FakeRunner):
        def __call__(self, command: list[str], out_dir: Path) -> int:
            seen.append(_statuses(tmp_path))
            return super().__call__(command, out_dir)

    run_pipeline(load_plan(_cfg()), tmp_path, Watching())
    assert seen == [["running", "pending"], ["finished", "running"]]
    assert _statuses(tmp_path) == ["finished", "finished"]
    first = _read(tmp_path)["stages"]["backbone"]
    assert first["folder"] == str(tmp_path / "backbone")
    best = first["checkpoints"]["best"]
    assert best["path"] == str(tmp_path / "backbone/checkpoints/best.ckpt")
    assert len(best["sha256"]) == 64
    assert [p.name for p in tmp_path.glob("pipeline*")] == [STATE]  # no temporary file is left


def test_resume_continues_the_stopped_stage(stopped: Path) -> None:
    assert _statuses(stopped) == ["finished", "interrupted"]
    old = _read(stopped)["id"]
    runner = _resume(stopped)
    assert list(runner.commands) == ["second"]
    command = runner.commands["second"]
    assert f"ckpt_path='{stopped / 'second/checkpoints/last.ckpt'}'" in command
    assert not any(a.startswith("init.") for a in command)  # the checkpoint has the weights
    assert _statuses(stopped) == ["finished", "finished"]
    assert _read(stopped)["id"] == old
    assert not _resume(stopped).commands  # nothing is left to do


def test_resume_after_a_failure(tmp_path: Path) -> None:
    for runner in (FakeRunner(fail="backbone"), FakeRunner(write=("last",))):
        out = tmp_path / str(len(runner.write))
        with pytest.raises(StageFailedError):
            run_pipeline(load_plan(_cfg()), out, runner)
        assert _statuses(out) == ["failed", "pending"]
        first, second = _resume(out).commands.values()
        assert any(a.startswith("ckpt_path=") for a in first)
        assert not any(a.startswith("ckpt_path=") for a in second)  # it had not started
        assert any(a.startswith("init.ckpt=") for a in second)


def test_a_stage_can_still_be_continued_after_an_earlier_one_fails(stopped: Path) -> None:
    state = PipelineState.load(stopped)
    state.update("backbone", status="interrupted")
    with pytest.raises(StageFailedError):
        _resume(stopped, runner=FakeRunner(fail="backbone"))
    assert _statuses(stopped) == ["failed", "interrupted"]
    assert any(a.startswith("ckpt_path=") for a in _resume(stopped).commands["second"])


def test_a_refused_resume_changes_nothing(stopped: Path) -> None:
    PipelineState.load(stopped).update("backbone", status="failed")
    (stopped / "backbone/checkpoints/last.ckpt").unlink()
    (stopped / "backbone/checkpoints/best.ckpt").unlink()
    before = _read(stopped)
    with pytest.raises(ConfigError, match="'second' has started"):
        _resume(stopped, "stages.second.init.weights=raw")
    assert _read(stopped) == before


def test_a_stage_stopped_before_its_first_checkpoint_starts_again(stopped: Path) -> None:
    (stopped / "second/checkpoints/last.ckpt").unlink()
    with pytest.raises(ConfigError, match=r"'second' has checkpoints .*delete"):
        _resume(stopped)  # best.ckpt alone cannot be continued
    (stopped / "second/checkpoints/best.ckpt").unlink()
    command = _resume(stopped).commands["second"]
    assert any(a.startswith("init.ckpt=") for a in command)
    assert not any(a.startswith("ckpt_path=") for a in command)


def test_resume_with_changed_config_lists_differences(stopped: Path) -> None:  # TC9
    change = "stages.backbone.overrides=['optim.lr=0.5','seed=7']"
    with pytest.raises(ConfigError, match=r"stage 'backbone' is finished") as err:
        _resume(stopped, change)
    assert "optim.lr: 0.0" in str(err.value)
    assert "-> 0.5" in str(err.value)
    assert "seed: 42 -> 7" in str(err.value)
    assert "optim.name" not in str(err.value)


def test_a_stage_that_has_started_keeps_its_first_weights(
    stopped: Path, tiny_ckpt: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with pytest.raises(ConfigError, match=r"'second' has started.*\n.*init\.weights: auto -> raw"):
        _resume(stopped, "stages.second.init.weights=raw")
    with pytest.raises(ConfigError, match=r"'second' has started.*\n.*init\.path"):
        _resume(stopped, f"stages.backbone.ckpt='{tiny_ckpt}'")
    caplog.set_level(logging.WARNING, logger="omni_vision.pipeline")
    runner = _resume(stopped, "stages.second.overrides=['model.neck.out_channels=64','seed=7']")
    assert "seed=7" in runner.commands["second"]
    assert "seed: 42 -> 7" in caplog.text


def test_a_replaced_checkpoint_is_noticed(stopped: Path) -> None:
    (stopped / "backbone/checkpoints/best.ckpt").write_text("other")
    with pytest.raises(ConfigError, match=r"best\.ckpt.*changed since stage 'backbone' finished"):
        _resume(stopped)


def test_resume_needs_a_pipeline_folder(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"resume: .*no pipeline\.json"):
        saved_config(tmp_path, [])


def test_saved_config_uses_the_overrides_of_the_first_run(tmp_path: Path) -> None:
    (tmp_path / STATE).touch()
    (tmp_path / ".hydra").mkdir()
    (tmp_path / ".hydra/overrides.yaml").write_text(
        "- pipeline=tiny\n- run_name=a\n- stages.second.init.ckpt=last\n"
    )
    cfg = saved_config(tmp_path, [f"resume='{tmp_path}'", "run_name=b"])
    assert cfg.stages.second.init.ckpt == "last"
    assert cfg.run_name == "b"
    assert cfg.resume is None


def test_stage_command_without_shell_and_redacted_state(tmp_path: Path) -> None:  # TC49
    secrets = ("+teachers.dinov3.api_key=abc1", "+teachers.dinov3.x={a: 1, token: abc2, b: 2}")
    stage: Stage = replace(load_plan(_cfg())[0], overrides=("logger=none", *secrets))
    with pytest.raises(StageFailedError):  # recorded before the stage runs
        run_pipeline([stage], tmp_path, FakeRunner(fail="backbone"))
    text = (tmp_path / STATE).read_text()
    assert "abc" not in text
    assert "+teachers.dinov3.api_key=***" in text
    assert "+teachers.dinov3.x={a: 1, token: ***, b: 2}" in text


def test_a_folder_is_used_by_one_pipeline_at_a_time(tmp_path: Path) -> None:
    with (
        lock(tmp_path),
        pytest.raises(ConfigError, match="still running"),
        lock(tmp_path),
    ):
        pytest.fail("locked twice")
    with lock(tmp_path) as held:  # released, and inherited by the stage
        code = f"import os; os.fstat({held})"
        assert run_stage([sys.executable, "-c", code], tmp_path, keep_open=(held,)) == 0
