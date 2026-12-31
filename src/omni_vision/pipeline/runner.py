"""Run the stages of a pipeline, each as its own ``cli.train`` process."""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path

from omni_vision.core.errors import StageFailedError
from omni_vision.pipeline.plan import Stage
from omni_vision.pipeline.state import PipelineState, sha256, stage_config
from omni_vision.utils.redact import redact_override

log = logging.getLogger("omni_vision.pipeline")

STOP_SECONDS = 30  # for a stage to end by itself after each signal
Runner = Callable[[list[str], Path], int]


def _quote(value: object) -> str:
    """A Hydra string: no character in it has a special meaning."""
    text = str(value)
    # Backslashes are literal, except in front of a quote or at the end.
    out, slashes = "", 0
    for char in text:
        if char == "'":
            out += "\\" * (slashes + 1)
        slashes = slashes + 1 if char == "\\" else 0
        out += char
    return f"'{out}{chr(92) * slashes}'"


def _list(values: Sequence[str]) -> str:
    return f"[{','.join(map(_quote, values))}]"


def stage_command(
    stage: Stage, out_dir: Path, init_ckpt: Path | None, last: Path | None = None
) -> list[str]:
    """The arguments of the training process, for use without a shell.

    ``last`` is the stage's own checkpoint to continue from.
    """
    command = [sys.executable, "-m", "omni_vision.cli.train", *stage.overrides]
    command += [f"freeze={_list(stage.freeze)}", f"hydra.run.dir={_quote(out_dir)}"]
    if last:
        command += [f"ckpt_path={_quote(last)}"]
    elif stage.init:
        command += [
            f"init.ckpt={_quote(init_ckpt)}",
            f"init.weights={stage.init.weights}",
            f"init.modules={_list(stage.init.modules)}",
        ]
    return command


def run_stage(
    command: list[str],
    out_dir: Path,
    env: Mapping[str, str] | None = None,
    keep_open: Sequence[int] = (),
) -> int:
    """Run ``command`` and return its exit code. If it fails or this process is stopped, every
    process of the stage is stopped too.

    ``env`` is the environment of the stage (default: that of this process), and ``keep_open``
    are file descriptors that it inherits.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    # In its own session, so that one signal reaches all its processes (there is one per GPU).
    process = subprocess.Popen(  # noqa: S603 - our own module, without a shell
        command, env=env, start_new_session=True, pass_fds=keep_open
    )
    # A stop signal exactly here leaves the stage running. Blocking signals would not help: the
    # stage would inherit that.
    code = None
    try:
        code = process.wait()
        return code
    finally:
        if code != 0:
            _stop(process)


def _stop(process: subprocess.Popen[bytes]) -> None:
    # SIGINT first: with several GPUs, Lightning can hang on SIGTERM.
    for number in (signal.SIGINT, signal.SIGTERM):
        if process.poll() is None:
            _signal_all(process, number)
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=STOP_SECONDS)
    _signal_all(process, signal.SIGKILL)  # also what outlived the first process
    process.wait()


def _signal_all(process: subprocess.Popen[bytes], number: signal.Signals) -> None:
    # Nothing is left to stop; macOS reports that as a missing permission.
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, number)


def checkpoint_path(out_dir: Path, stage: Stage, which: str = "best") -> Path:
    return stage.ckpt or out_dir / stage.name / "checkpoints" / f"{which}.ckpt"


def run_pipeline(
    stages: Sequence[Stage],
    out_dir: Path,
    runner: Runner = run_stage,
    state: PipelineState | None = None,
) -> dict[str, Path]:
    """Run ``stages`` in order; returns the best checkpoint of each.

    With the ``state`` of an earlier run in ``out_dir``, finished stages are skipped and a stage
    that was stopped continues from its last checkpoint.
    """
    state = state or PipelineState(out_dir)
    by_name = {s.name: s for s in stages}
    configs = {s.name: stage_config(s, by_name) for s in stages if not s.ckpt}
    last: dict[str, Path | None] = {}  # of the stages that are still to be trained
    for stage in stages:  # before the first one starts
        if stage.ckpt or state.is_finished(stage, configs[stage.name]):
            continue
        folder = checkpoint_path(out_dir, stage).parent
        last[stage.name] = state.continue_from(stage, configs[stage.name], folder)
    for name, ckpt in last.items():
        if not ckpt:  # the others keep their status until it is their turn
            state.update(name, status="pending")
    for number, stage in enumerate(stages, 1):
        title = f"stage '{stage.name}' ({number}/{len(stages)})"
        if stage.ckpt:
            log.info("%s is skipped: it uses %s", title, stage.ckpt)
            state.update(stage.name, status="reused", checkpoints={"best": _file(stage.ckpt)})
        elif stage.name not in last:
            log.info("%s is skipped: it is finished", title)
        else:
            source = None
            if stage.init:
                source = checkpoint_path(out_dir, by_name[stage.init.stage], stage.init.ckpt)
            command = stage_command(stage, out_dir / stage.name, source, last[stage.name])
            state.update(
                stage.name,
                command=[redact_override(a) for a in command],
                config=configs[stage.name],
                folder=str(out_dir / stage.name),
            )
            _train(stage, title, command, out_dir, runner, state)
    return {s.name: checkpoint_path(out_dir, s) for s in stages}


def _file(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": sha256(path)}


def _train(
    stage: Stage,
    title: str,
    command: list[str],
    out_dir: Path,
    runner: Runner,
    state: PipelineState,
) -> None:
    folder = out_dir / stage.name
    # Not the command: an override can hold a secret.
    log.info("%s starts in %s", title, folder)
    state.update(stage.name, status="running")
    start = time.monotonic()
    try:
        code = runner(command, folder)
    except (KeyboardInterrupt, SystemExit):
        state.update(stage.name, status="interrupted")
        log.error("stopped during %s; continue with resume='%s'", title, out_dir)
        raise
    problem = f"failed with exit code {code}" if code != 0 else ""
    files = {which: checkpoint_path(out_dir, stage, which) for which in ("best", "last")}
    for path in files.values():
        if not problem and not path.is_file():
            problem = f"ended without a checkpoint: {path}"
    if problem:
        state.update(stage.name, status="failed")
        raise StageFailedError(f"stage '{stage.name}' {problem}; later stages were not started")
    checkpoints = {which: _file(path) for which, path in files.items()}
    state.update(stage.name, status="finished", checkpoints=checkpoints)
    log.info("%s finished in %.0f s", title, time.monotonic() - start)
