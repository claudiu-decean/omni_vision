"""Run the stages of a pipeline, each as its own ``cli.train`` process."""

from __future__ import annotations

import logging
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path

from omni_vision.core.errors import StageFailedError
from omni_vision.pipeline.plan import Stage

log = logging.getLogger("omni_vision.pipeline")

STOP_SECONDS = 30  # for a stage to end by itself after Ctrl-C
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


def stage_command(stage: Stage, out_dir: Path, init_ckpt: Path | None) -> list[str]:
    """The arguments of the training process, for use without a shell."""
    command = [sys.executable, "-m", "omni_vision.cli.train", *stage.overrides]
    command += [f"freeze={_list(stage.freeze)}", f"hydra.run.dir={_quote(out_dir)}"]
    if stage.init:
        command += [
            f"init.ckpt={_quote(init_ckpt)}",
            f"init.weights={stage.init.weights}",
            f"init.modules={_list(stage.init.modules)}",
        ]
    return command


def run_stage(command: list[str], out_dir: Path, env: Mapping[str, str] | None = None) -> int:
    """Run ``command`` and return its exit code. No process is left behind if this one is stopped.

    ``env`` is the environment of the stage (default: that of this process).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(command, env=env)  # noqa: S603 - our own module, without a shell
    try:
        return process.wait()
    except KeyboardInterrupt:  # the terminal sent Ctrl-C to the stage too, so let it finish
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=STOP_SECONDS)
        raise
    finally:
        if process.poll() is None:
            process.terminate()
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=STOP_SECONDS)
            if process.poll() is None:
                process.kill()
                process.wait()


def checkpoint_path(out_dir: Path, stage: Stage, which: str = "best") -> Path:
    return stage.ckpt or out_dir / stage.name / "checkpoints" / f"{which}.ckpt"


def run_pipeline(
    stages: Sequence[Stage], out_dir: Path, runner: Runner = run_stage
) -> dict[str, Path]:
    """Run ``stages`` in order; returns the best checkpoint of each."""
    by_name = {s.name: s for s in stages}
    for number, stage in enumerate(stages, 1):
        title = f"stage '{stage.name}' ({number}/{len(stages)})"
        if stage.ckpt:
            log.info("%s is skipped: it uses %s", title, stage.ckpt)
            continue
        source = None
        if stage.init:
            source = checkpoint_path(out_dir, by_name[stage.init.stage], stage.init.ckpt)
        command = stage_command(stage, out_dir / stage.name, source)
        log.info("%s starts: %s", title, shlex.join(command))
        start = time.monotonic()
        try:
            code = runner(command, out_dir / stage.name)
        except (KeyboardInterrupt, SystemExit):
            log.error("stopped during %s; its checkpoints are in %s", title, out_dir / stage.name)
            raise
        if code != 0:
            raise StageFailedError(
                f"stage '{stage.name}' failed with exit code {code}; later stages were not started"
            )
        for which in ("best", "last"):
            if not (path := checkpoint_path(out_dir, stage, which)).is_file():
                raise StageFailedError(f"stage '{stage.name}' ended without a checkpoint: {path}")
        log.info("%s finished in %.0f s", title, time.monotonic() - start)
    return {s.name: checkpoint_path(out_dir, s) for s in stages}
