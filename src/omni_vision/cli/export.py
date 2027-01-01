"""Export: ``python -m omni_vision.cli.export ckpt=<path> [format=onnx|coreml]``.

Only the student, neck and heads are exported, for a distilled student or a detector. The result is
run and compared with PyTorch; a mismatch is an error.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import hydra
from omegaconf import DictConfig

from omni_vision.config import CONFIG_DIR
from omni_vision.core.errors import ConfigError
from omni_vision.export.coreml import export_coreml
from omni_vision.export.onnx import export_onnx
from omni_vision.export.wrapper import ExportWrapper, Parity, example_inputs
from omni_vision.training.checkpoint import load_student

log = logging.getLogger("omni_vision.export")

CHOICES = {"format": ("onnx", "coreml"), "precision": ("fp16", "fp32")}


@dataclass(frozen=True)
class ExportResult:
    path: Path
    parity: dict[str, Parity]


def export(cfg: DictConfig) -> ExportResult:
    for key, allowed in CHOICES.items():
        unset = key == "precision" and cfg[key] is None
        if not unset and cfg[key] not in allowed:
            raise ConfigError(f"{key} '{cfg[key]}' is not supported. Use one of: {allowed}")
    if cfg.format == "coreml" and sys.platform != "darwin":
        raise RuntimeError("CoreML export needs macOS; use format=onnx on this machine")

    student = load_student(cfg.ckpt)
    detector = student.model.bev_encoder is not None
    if detector and cfg.format == "coreml" and cfg.precision == "fp16":
        # Half precision moved boxes by up to 9 cm, and CoreML could not always load the model.
        raise ConfigError("a detector exports to CoreML in fp32 only; remove precision=fp16")
    wrapper = ExportWrapper(student.model).eval()
    examples = [example_inputs(student, seed) for seed in (0, 1, 2)]
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg.format == "onnx":
        path = out_dir / f"{cfg.name}.onnx"
        parity = export_onnx(wrapper, examples, path)
    else:
        path = out_dir / f"{cfg.name}.mlpackage"
        fp16 = not detector and cfg.precision != "fp32"
        parity = export_coreml(wrapper, examples, path, fp16=fp16)
    log.info("wrote %s", path)
    log.info("inputs %s", {name: list(examples[0][name].shape) for name in wrapper.input_names})
    for name, p in parity.items():
        log.info("parity %s: abs %.3g, rel %.3g", name, p.absolute, p.relative)
    return ExportResult(path, parity)


@hydra.main(config_path=str(CONFIG_DIR), config_name="export", version_base="1.3")
def main(cfg: DictConfig) -> None:  # pragma: no cover - thin entry point
    export(cfg)


if __name__ == "__main__":  # pragma: no cover
    main()
