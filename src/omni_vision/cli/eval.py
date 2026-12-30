"""Evaluate: ``python -m omni_vision.cli.eval ckpt=<path>``.

Compares the student with its teachers on the val split, without labels. Writes ``eval.json``
and ``pca/*.png`` to ``out_dir`` and sends the scores to the tracker.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import hydra
import torch
from lightning.pytorch.loggers import MLFlowLogger
from omegaconf import DictConfig, OmegaConf

from omni_vision.components import build_teachers
from omni_vision.config import CONFIG_DIR, active_teachers
from omni_vision.core.errors import ConfigError
from omni_vision.data.datamodule import OmniDataModule
from omni_vision.eval.evaluate import evaluate
from omni_vision.eval.zero_shot import ZeroShot
from omni_vision.teachers.base import TextTeacher
from omni_vision.training.checkpoint import load_student
from omni_vision.training.loggers import build_logger, log_run_info
from omni_vision.utils.device import apply_env, resolve_device

log = logging.getLogger("omni_vision.eval")


def _scores(result: dict[str, Any]) -> dict[str, float]:
    out = {f"eval/{t}/{m}": v for t, ms in result["agreement"].items() for m, v in ms.items()}
    zero_shot = result["zero_shot"].items()
    return out | {f"eval/zero_shot/{k}/top1_agreement": v["top1_agreement"] for k, v in zero_shot}


def run_eval(cfg: DictConfig) -> dict[str, Any]:
    plain: dict[str, Any] = OmegaConf.to_container(cfg, resolve=True)  # type: ignore[assignment]
    device = resolve_device(plain["trainer"])
    apply_env(device.env)
    student = load_student(plain["ckpt"], weights=plain["weights"])
    train_cfg = student.cfg
    names = active_teachers(train_cfg)

    prompts = plain.get("prompts") or {}
    text_teacher = str(prompts.get("teacher"))
    teacher_cfgs = {n: dict(train_cfg["teachers"][n]) for n in names}
    if prompts and text_teacher not in names:
        log.warning("zero-shot is skipped: no task distills '%s' (has: %s)", text_teacher, names)
        prompts = {}
    if prompts:
        teacher_cfgs[text_teacher]["load_text"] = True
    teachers = build_teachers(teacher_cfgs).to(torch.device(device.accelerator))
    zero_shot = {}
    if prompts:
        text = teachers[text_teacher]
        if not isinstance(text, TextTeacher):
            raise ConfigError(f"prompts.teacher '{text_teacher}' cannot encode text")
        zero_shot = {k: ZeroShot(text, labels) for k, labels in prompts["sets"].items()}

    data_cfg = {**train_cfg["data"], **plain["data"], "augment": False}
    data = OmniDataModule(data_cfg, seed=int(train_cfg["seed"]))
    data.setup()
    out_dir = Path(plain["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    result = evaluate(
        student.model,
        teachers,
        data.val_dataloader(),
        torch.device(device.accelerator),
        zero_shot=zero_shot,
        text_teacher=text_teacher,
        pca_samples=int(plain["pca_samples"]),
        out_dir=out_dir,
    )
    result = {"ckpt": str(plain["ckpt"]), "weights": plain["weights"], **result}
    path = out_dir / "eval.json"
    path.write_text(json.dumps(result, indent=2))

    scores = _scores(result)
    logger = build_logger(plain["logger"], out_dir, run_name=str(plain["run_name"]))
    if logger is not False:
        log_run_info(logger, plain)
        logger.log_metrics(scores)
        if isinstance(logger, MLFlowLogger):
            logger.experiment.log_artifact(logger.run_id, str(path))
            if (out_dir / "pca").is_dir():
                logger.experiment.log_artifacts(logger.run_id, str(out_dir / "pca"), "pca")
        logger.finalize("success")
    for name, value in scores.items():
        log.info("%s: %.4f", name, value)
    log.info("wrote %s", path)
    return result


@hydra.main(config_path=str(CONFIG_DIR), config_name="eval", version_base="1.3")
def main(cfg: DictConfig) -> None:  # pragma: no cover - thin entry point
    run_eval(cfg)


if __name__ == "__main__":  # pragma: no cover
    main()
