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

from omegaconf import OmegaConf
from yaml import YAMLError  # type: ignore[import-untyped]  # comes with omegaconf

from omni_vision.config import compose
from omni_vision.core.errors import ConfigError
from omni_vision.pipeline.plan import Stage
from omni_vision.utils.redact import redact

log = logging.getLogger("omni_vision.pipeline")

STATE = "pipeline.json"
OVERRIDES = "pipeline_overrides.yaml"
LOCK = ".pipeline.lock"
STARTED = ("running", "interrupted", "failed")  # "running": the pipeline was killed
# Settings that do not change what a finished stage has produced.
NO_EFFECT = (
    *("logger", "run_name", "output_dir", "data.num_workers"),
    "model.bev_encoder.recompute_layers",
)


class PipelineState:
    """The status, config and checkpoints of each stage. Secrets are left out.

    ``overrides`` are those of the pipeline itself, for a later resume. They may hold secrets, so
    they have their own file, like Hydra's.
    """

    def __init__(self, out_dir: Path, overrides: Sequence[str] = ()) -> None:
        self.out_dir = out_dir
        self.id = f"{out_dir.name}-{uuid.uuid4().hex[:8]}"  # a tag of every stage's tracker run
        self.stages: dict[str, dict[str, Any]] = {}
        self.overrides = list(overrides)

    @classmethod
    def load(cls, out_dir: Path) -> PipelineState:
        state = cls(out_dir)
        try:
            data = json.loads((out_dir / STATE).read_text())
            state.id, state.stages = data["id"], data["stages"]
            saved: Any = OmegaConf.to_container(OmegaConf.load(out_dir / OVERRIDES))
        except (OSError, ValueError, KeyError, TypeError, YAMLError) as err:
            files = f"{STATE} or {OVERRIDES}"
            raise ConfigError(f"{files} in {out_dir} is missing or damaged: {err!r}") from err
        state.overrides = saved
        return state

    def save_overrides(self) -> None:
        """Only once a run is accepted: Hydra's own copy is replaced by a refused one too."""
        _replace(self.out_dir / OVERRIDES, OmegaConf.to_yaml(self.overrides))

    def update(self, stage: str, **values: Any) -> None:
        self.stages[stage] = {**self.stages.get(stage, {}), **values}
        text = json.dumps({"id": self.id, "stages": self.stages}, indent=2)
        _replace(self.out_dir / STATE, text + "\n")

    def file(self, path: Path) -> dict[str, str]:
        """How a checkpoint is recorded; one in the pipeline's folder can be moved with it."""
        inside = path.is_relative_to(self.out_dir)
        shown = path.relative_to(self.out_dir) if inside else path
        return {"path": str(shown), "sha256": sha256(path)}

    def check_reused(self, stage: Stage) -> None:
        for ckpt in self.stages.get(stage.name, {}).get("checkpoints", {}).values():
            if stage.ckpt and self.out_dir / ckpt["path"] == stage.ckpt:
                self._check_file(stage, ckpt)

    def _check_file(self, stage: Stage, ckpt: Mapping[str, str]) -> None:
        path = self.out_dir / ckpt["path"]
        if not path.is_file():
            raise ConfigError(f"{path} of the finished stage '{stage.name}' is missing")
        if sha256(path) != ckpt["sha256"]:
            raise ConfigError(f"{path} has changed since stage '{stage.name}' finished")

    def is_finished(self, stage: Stage, config: Mapping[str, Any]) -> bool:
        """Raises ``ConfigError`` if it finished with another config or its files changed."""
        record = self.stages.get(stage.name, {})
        if record.get("status") != "finished":
            return False
        changed = differences(record["config"], config)
        if changed := {k: v for k, v in changed.items() if not k.startswith(NO_EFFECT)}:
            raise ConfigError(
                f"stage '{stage.name}' is finished, but its config has changed since:\n"
                f"  {_shown(changed)}\nUndo the change, or start a new pipeline"
            )
        for ckpt in record["checkpoints"].values():
            self._check_file(stage, ckpt)
        return True

    def continue_from(self, stage: Stage, config: Mapping[str, Any], folder: Path) -> Path | None:
        """The checkpoint to continue an unfinished stage from; ``None`` starts it anew."""
        record, last = self.stages.get(stage.name, {}), folder / "last.ckpt"
        started = record.get("status") in STARTED
        changed = differences(record["config"], config) if started else {}
        if started and last.is_file():
            if record["folder"] != str(folder):  # Lightning would lose track of best.ckpt
                raise ConfigError(
                    f"stage '{stage.name}' was trained in {record['folder']}, so it cannot "
                    f"continue in {folder}: move it back, or delete its checkpoints"
                )
            if any(key.split(".")[0] == "init" for key in changed):
                raise ConfigError(
                    f"stage '{stage.name}' has started, so it cannot start from other weights:\n"
                    f"  {_shown(changed)}\nUndo the change, or start a new pipeline"
                )
        elif any(folder.glob("*.ckpt")):
            # Lightning would keep an old best.ckpt and write best-v1.ckpt next to it.
            raise ConfigError(
                f"stage '{stage.name}' has checkpoints in {folder} that it cannot continue "
                f"from. Resume their pipeline with resume=<its folder>, choose another "
                f"hydra.run.dir, or delete them"
            )
        if changed:
            log.warning(
                "stage '%s' continues with a changed config:\n  %s", stage.name, _shown(changed)
            )
        return last if last.is_file() else None


def _replace(path: Path, text: str) -> None:
    """Never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(f"{path.name}.tmp")
    new.write_text(text)
    os.replace(new, path)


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


def pipeline_folder(resume: str | Path) -> Path:
    out_dir = Path(resume).resolve()
    if not (out_dir / STATE).is_file():
        raise ConfigError(f"resume: {out_dir} has no {STATE}, so it is not a pipeline's folder")
    return out_dir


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
