"""Running a pipeline: stage order, checkpoint hand-over and failures."""

import os
import signal
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import DictConfig, OmegaConf, open_dict

from omni_vision.cli import pipeline as cli
from omni_vision.config import compose
from omni_vision.core.errors import ConfigError, StageFailedError
from omni_vision.pipeline import runner as runner_module
from omni_vision.pipeline.plan import Stage, load_plan
from omni_vision.pipeline.runner import Runner, run_pipeline, run_stage, stage_command
from omni_vision.pipeline.state import PipelineState
from tests.unit.test_pipeline import _cfg


class FakeRunner:
    """Records the commands; a stage "trains" by writing its checkpoints."""

    def __init__(
        self, fail: str = "", code: int = 3, write: tuple[str, ...] = ("best", "last")
    ) -> None:
        self.commands: dict[str, list[str]] = {}
        self.fail, self.code, self.write = fail, code, write

    def __call__(self, command: list[str], out_dir: Path) -> int:
        self.commands[out_dir.name] = command
        (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        for name in self.write:
            (out_dir / "checkpoints" / f"{name}.ckpt").touch()
        return self.code if out_dir.name == self.fail else 0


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
        load_plan(
            _cfg(
                "stages.second.init.ckpt=last",
                "stages.second.init.weights=raw",
                "stages.second.init.modules=[neck]",
                "stages.second.overrides=[]",
            )
        ),
        tmp_path,
        runner,
    )
    assert any(a.endswith("backbone/checkpoints/last.ckpt'") for a in runner.commands["second"])
    assert "init.weights=raw" in runner.commands["second"]
    assert "init.modules=['neck']" in runner.commands["second"]


def test_existing_ckpt_skips_stage(tiny_ckpt: Path, tmp_path: Path) -> None:  # TC7
    runner = FakeRunner()
    plan = load_plan(_cfg(f"stages.backbone.ckpt='{tiny_ckpt}'"))
    done = run_pipeline(plan, tmp_path, runner)
    assert list(runner.commands) == ["second"]
    assert f"init.ckpt='{tiny_ckpt}'" in runner.commands["second"]
    assert done["backbone"] == tiny_ckpt


def test_failed_stage_stops_pipeline_and_is_named(tmp_path: Path) -> None:  # TC10
    for code in (3, -9):  # -9: killed, for example because the memory was full
        runner = FakeRunner(fail="backbone", code=code)
        with pytest.raises(
            StageFailedError, match=f"stage 'backbone' failed with exit code {code}"
        ):
            run_pipeline(load_plan(_cfg()), tmp_path / str(code), runner)
        assert list(runner.commands) == ["backbone"]
    for missing, written in (("best", "last"), ("last", "best")):
        with pytest.raises(StageFailedError, match=rf"'backbone' .*{missing}\.ckpt"):
            run_pipeline(load_plan(_cfg()), tmp_path / missing, FakeRunner(write=(written,)))


def test_a_folder_with_checkpoints_is_not_trained_in_again(tmp_path: Path, tiny_ckpt: Path) -> None:
    # Lightning would write best-v1.ckpt, and the next stage would start from the old best.ckpt.
    old = tmp_path / "second/checkpoints/best.ckpt"
    old.parent.mkdir(parents=True)
    old.touch()
    runner = FakeRunner()
    with pytest.raises(ConfigError, match=r"'second' has checkpoints.*resume="):
        run_pipeline(load_plan(_cfg()), tmp_path, runner)
    assert not runner.commands  # found before the first stage trains
    old.rename(old.with_name(".DS_Store"))  # other files are not in the way
    (tmp_path / "backbone/checkpoints").mkdir(parents=True)
    (tmp_path / "backbone/checkpoints/best.ckpt").touch()
    run_pipeline(load_plan(_cfg(f"stages.backbone.ckpt='{tiny_ckpt}'")), tmp_path, runner)
    assert list(runner.commands) == ["second"]  # a stage that is not trained may have some


def test_overrides_are_not_logged(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO", logger="omni_vision.pipeline")
    stage = replace(load_plan(_cfg())[0], overrides=("+logger.api_key=abc123",))
    run_pipeline([stage], tmp_path, FakeRunner())
    assert "stage 'backbone' (1/1) starts" in caplog.text
    assert "abc123" not in caplog.text


def test_run_stage_returns_the_exit_code_and_needs_no_shell(tmp_path: Path) -> None:
    code = "import sys; sys.exit(0 if sys.argv[1] == '$(exit 1); *' else 5)"
    assert run_stage([sys.executable, "-c", code, "$(exit 1); *"], tmp_path) == 0
    assert run_stage([sys.executable, "-c", code, "x"], tmp_path) == 5
    code = "import os, sys; sys.exit(int(os.environ['CODE']))"
    assert run_stage([sys.executable, "-c", code], tmp_path, env={"CODE": "7"}) == 7


STAGE = """
import os, pathlib, signal, sys, time
folder, handled, *ignored = sys.argv[1:]

def finish(*_):
    time.sleep(0.5)  # such as saving a checkpoint
    (pathlib.Path(folder) / "finished").touch()
    sys.exit(0)

for name in ignored:
    signal.signal(getattr(signal, name), signal.SIG_IGN)
if handled != "none":
    signal.signal(getattr(signal, handled), finish)
if os.fork() == 0:  # like the process of a second GPU, and it never stops by itself
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    (pathlib.Path(folder) / "child.tmp").write_text(str(os.getpid()))
    os.rename(pathlib.Path(folder) / "child.tmp", pathlib.Path(folder) / "child")
time.sleep(60)
"""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.parametrize(
    ("wait", "arguments", "finishes"),
    [
        (20, ["SIGINT"], True),
        (1, ["SIGTERM", "SIGINT"], True),
        (0.2, ["none", "SIGINT", "SIGTERM"], False),
    ],
)
def test_stopping_ends_every_process_of_the_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wait: float,
    arguments: list[str],
    finishes: bool,
) -> None:
    monkeypatch.setattr(runner_module, "STOP_SECONDS", wait)
    child = tmp_path / "child"

    def interrupt() -> None:
        end = time.monotonic() + 30
        while not child.exists() and time.monotonic() < end:
            time.sleep(0.01)
        os.kill(os.getpid(), signal.SIGINT)

    thread = threading.Thread(target=interrupt)
    thread.start()
    with pytest.raises(KeyboardInterrupt):
        run_stage([sys.executable, "-c", STAGE, str(tmp_path), *arguments], tmp_path)
    thread.join()
    assert (tmp_path / "finished").exists() == finishes  # it gets time to save its work
    pid, end = int(child.read_text()), time.monotonic() + 10
    while _alive(pid) and time.monotonic() < end:
        time.sleep(0.01)
    assert not _alive(pid)


def test_a_failed_stage_leaves_no_process_behind(tmp_path: Path) -> None:
    code = "import os, sys, time\nif os.fork() == 0:\n    time.sleep(60)\n"
    code += "open(sys.argv[1], 'w').write(str(os.getpgrp()))\nos._exit(3)"
    assert run_stage([sys.executable, "-c", code, str(tmp_path / "group")], tmp_path) == 3
    group, end = int((tmp_path / "group").read_text()), time.monotonic() + 10
    while time.monotonic() < end:
        try:
            os.killpg(group, 0)
        except (ProcessLookupError, PermissionError):
            return
        time.sleep(0.01)
    pytest.fail("the child of the failed stage is still running")


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT])
def test_only_the_first_stop_signal_counts(number: signal.Signals) -> None:
    before = {n: signal.getsignal(n) for n in cli.STOP_SIGNALS}
    try:
        cli.handle_stop_signals()
        with pytest.raises(SystemExit) as stopped:
            signal.raise_signal(number)
        assert stopped.value.code == 128 + number
        for again in cli.STOP_SIGNALS:  # must not interrupt the cleanup
            signal.raise_signal(again)
    finally:
        for n, handler in before.items():
            signal.signal(n, handler)


def test_nohup_is_respected() -> None:
    before = {n: signal.getsignal(n) for n in cli.STOP_SIGNALS}
    try:
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        cli.handle_stop_signals()
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
    finally:
        for n, handler in before.items():
            signal.signal(n, handler)


def test_stages_get_the_environment_from_before_the_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def changes_environment(cfg: DictConfig) -> list[Stage]:
        monkeypatch.setenv("SET_BY_CHECK", "1")
        return []

    def runs_a_stage(
        stages: list[Stage], out_dir: Path, runner: Runner, state: PipelineState
    ) -> dict[str, Path]:
        code = "import os, sys; sys.exit('SET_BY_CHECK' in os.environ)"
        assert runner([sys.executable, "-c", code], out_dir) == 0
        return {}

    monkeypatch.delenv("SET_BY_CHECK", raising=False)
    hydra_cfg = SimpleNamespace(
        runtime=SimpleNamespace(output_dir=str(tmp_path)),
        overrides=SimpleNamespace(task=[]),
    )
    monkeypatch.setattr(cli, "HydraConfig", SimpleNamespace(get=lambda: hydra_cfg))
    monkeypatch.setattr(cli, "load_plan", changes_environment)
    monkeypatch.setattr(cli, "run_pipeline", runs_a_stage)
    monkeypatch.setattr(cli, "handle_stop_signals", lambda: None)
    cli.main(OmegaConf.create())
    assert os.environ["SET_BY_CHECK"] == "1"


def test_command_values_survive_hydra(tmp_path: Path) -> None:
    plan = load_plan(_cfg())
    for name in ("a,b [c] {d} \\'e' $f=1.ckpt", "ends with \\", "\\\\'"):
        command = stage_command(plan[1], tmp_path / "x", tmp_path / name)
        cfg = compose([a for a in command[3:] if not a.startswith("hydra.")])
        assert cfg.init.ckpt == str(tmp_path / name)
