"""What a pipeline has done so far (``pipeline.json``), so that it can be resumed."""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from omni_vision.config import compose
from omni_vision.core.errors import ConfigError
from omni_vision.pipeline.plan import Stage
from omni_vision.utils.redact import redact

log = logging.getLogger("omni_vision.pipeline")

STATE = "pipeline.json"
LOCK = ".pipeline.lock"
STARTED = ("running", "interrupted", "failed")  # "running": the pipeline was killed


class PipelineState:
    """The status, command, config and checkpoints of each stage. Secrets are left out."""

    def __init__(self, out_dir: Path) -> None:
        self.path = out_dir / STATE
        self.id = f"{out_dir.name}-{uuid.uuid4().hex[:8]}"  # a tag of every stage's tracker run
        self.stages: dict[str, dict[str, Any]] = {}

    @classmethod
    def load(cls, out_dir: Path) -> PipelineState:
        state = cls(out_dir)
        data = json.loads(state.path.read_text())
        state.id, state.stages = data["id"], data["stages"]
        return state

    def update(self, stage: str, **values: Any) -> None:
        self.stages[stage] = {**self.stages.get(stage, {}), **values}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = self.path.with_suffix(".tmp")
        new.write_text(json.dumps({"id": self.id, "stages": self.stages}, indent=2) + "\n")
        os.replace(new, self.path)  # never leaves half a file

    def is_finished(self, stage: Stage, config: Mapping[str, Any]) -> bool:
        """Raises ``ConfigError`` if it finished with another config or its files changed."""
        record = self.stages.get(stage.name, {})
        if record.get("status") != "finished":
            return False
        if changed := differences(record["config"], config):
            raise ConfigError(
                f"stage '{stage.name}' is finished, but its config has changed since:\n"
                f"  {_shown(changed)}\nUndo the change, or start a new pipeline"
            )
        for ckpt in record["checkpoints"].values():
            path = Path(ckpt["path"])
            if not path.is_file() or sha256(path) != ckpt["sha256"]:
                raise ConfigError(f"{path} has changed since stage '{stage.name}' finished")
        return True

    def continue_from(self, stage: Stage, config: Mapping[str, Any], folder: Path) -> Path | None:
        """The checkpoint to continue an unfinished stage from; ``None`` starts it anew."""
        record, last = self.stages.get(stage.name, {}), folder / "last.ckpt"
        if record.get("status") not in STARTED or not last.is_file():
            if any(folder.glob("*.ckpt")):
                # Lightning would keep an old best.ckpt and write best-v1.ckpt next to it.
                raise ConfigError(
                    f"stage '{stage.name}' has checkpoints in {folder} that it cannot continue "
                    f"from. Resume their pipeline with resume=<its folder>, choose another "
                    f"hydra.run.dir, or delete them"
                )
            return None
        changed = differences(record["config"], config)
        if any(key.split(".")[0] == "init" for key in changed):
            raise ConfigError(
                f"stage '{stage.name}' has started, so it cannot start from other weights:\n"
                f"  {_shown(changed)}\nUndo the change, or start a new pipeline"
            )
        if changed:
            log.warning(
                "stage '%s' continues with a changed config:\n  %s", stage.name, _shown(changed)
            )
        return last


def stage_config(stage: Stage, stages: Mapping[str, Stage]) -> dict[str, Any]:
    """The training config of ``stage`` without secrets, and before a device is chosen."""
    cfg: Any = redact(OmegaConf.to_container(compose(stage.overrides), resolve=True))
    cfg |= {"freeze": stage.freeze, "init": None}
    if stage.init:
        cfg["init"] = {**asdict(stage.init), "path": stages[stage.init.stage].ckpt}
    plain: dict[str, Any] = json.loads(json.dumps(cfg, default=str))  # as it is read back
    return plain


def _flat(node: Any, prefix: str = "") -> dict[str, Any]:
    if not isinstance(node, Mapping) or not node:
        return {prefix.rstrip("."): node}
    return {k: v for key in node for k, v in _flat(node[key], f"{prefix}{key}.").items()}


def differences(old: Mapping[str, Any], new: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    before, after = _flat(old), _flat(new)
    return {
        k: (before.get(k), after.get(k))
        for k in sorted({*before, *after})
        if before.get(k) != after.get(k)
    }


def _shown(changed: Mapping[str, tuple[Any, Any]]) -> str:
    return "\n  ".join(f"{key}: {old} -> {new}" for key, (old, new) in changed.items())


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def saved_config(out_dir: Path, overrides: Sequence[str]) -> DictConfig:
    """The config of the pipeline in ``out_dir``, changed by ``overrides``."""
    if not (out_dir / STATE).is_file():
        raise ConfigError(f"resume: {out_dir} has no {STATE}, so it is not a pipeline's folder")
    saved: Any = OmegaConf.to_container(OmegaConf.load(out_dir / ".hydra" / "overrides.yaml"))
    new = [o for o in overrides if o.split("=")[0] != "resume"]
    return compose([*saved, *new], config_name="pipeline")


@contextmanager
def lock(out_dir: Path) -> Iterator[int]:
    """Keep other pipelines out of ``out_dir``.

    Yields a file descriptor for the stages to inherit: the folder then also stays locked while
    a stage is still training after its pipeline was killed.
    """
    with (out_dir / LOCK).open("w") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as err:
            raise ConfigError(
                f"a pipeline or one of its stages is still running in {out_dir}"
            ) from err
        yield file.fileno()
