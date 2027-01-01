"""Evaluate: ``python -m omni_vision.cli.eval ckpt=<path>``.

Compares the student with its teachers on the val split, without labels. A detector is compared
with the labeled boxes instead. Writes ``eval.json`` and ``pca/*.png``, or for a detector
``results_<task>.json`` in the nuScenes format and ``bev/*.png``, to ``out_dir`` and sends the
scores to the tracker.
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

from omni_vision.cli.train import warn_about_leaks
from omni_vision.components import build_teachers
from omni_vision.config import CONFIG_DIR, active_teachers
from omni_vision.core.errors import ConfigError
from omni_vision.data.datamodule import OmniDataModule
from omni_vision.eval.detection import detection_tasks, evaluate_detector
from omni_vision.eval.evaluate import evaluate
from omni_vision.eval.files import IMAGE_FOLDERS
from omni_vision.eval.zero_shot import ZeroShot
from omni_vision.teachers.base import TextTeacher
from omni_vision.training.checkpoint import LoadedStudent, check_cameras, load_student
from omni_vision.training.loggers import build_logger, log_run_info
from omni_vision.utils.device import apply_env, resolve_device

log = logging.getLogger("omni_vision.eval")


def _scores(result: dict[str, Any]) -> dict[str, float]:
    if "detection" in result:
        tasks = result["detection"].items()
        return {f"eval/{t}/{m}": v for t, ms in tasks for m, v in ms.items()}
    out = {f"eval/{t}/{m}": v for t, ms in result["agreement"].items() for m, v in ms.items()}
    zero_shot = result["zero_shot"].items()
    return out | {f"eval/zero_shot/{k}/top1_agreement": v["top1_agreement"] for k, v in zero_shot}


def _val_data(student: LoadedStudent, plain: dict[str, Any]) -> OmniDataModule:
    """The val split of the training data, with the overrides in ``data``."""
    data_cfg = {**student.cfg["data"], **plain["data"], "augment": False}
    data = OmniDataModule(data_cfg, seed=int(student.cfg["seed"]))
    data.setup()
    return data


def _evaluate_detector(
    student: LoadedStudent, plain: dict[str, Any], device: torch.device, out_dir: Path
) -> dict[str, Any]:
    trained, used = student.cfg["data"], {**student.cfg["data"], **plain["data"]}
    check_cameras(student.model, ["bev_encoder"], used, trained)
    now, then = (sorted(d.get("history") or []) for d in (used, trained))
    if student.model.temporal is not None and now != then:
        raise ConfigError(
            f"data.history is {used.get('history')}, but the detector was trained with "
            f"{trained.get('history')}; use the same"
        )
    warn_about_leaks(student.data_history, {**student.cfg, "data": used}, ckpt="the checkpoint")
    return evaluate_detector(
        student.model,
        _val_data(student, plain).val_dataloader(),
        device,
        bev_samples=int(plain["bev_samples"]),
        bev_score=float(plain["bev_score"]),
        out_dir=out_dir,
    )


def _compare_with_teachers(
    student: LoadedStudent, plain: dict[str, Any], device: torch.device, out_dir: Path
) -> dict[str, Any]:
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
    teachers = build_teachers(teacher_cfgs).to(device)
    zero_shot = {}
    if prompts:
        text = teachers[text_teacher]
        if not isinstance(text, TextTeacher):
            raise ConfigError(f"prompts.teacher '{text_teacher}' cannot encode text")
        zero_shot = {k: ZeroShot(text, labels) for k, labels in prompts["sets"].items()}

    return evaluate(
        student.model,
        teachers,
        _val_data(student, plain).val_dataloader(),
        device,
        zero_shot=zero_shot,
        text_teacher=text_teacher,
        pca_samples=int(plain["pca_samples"]),
        out_dir=out_dir,
    )


def run_eval(cfg: DictConfig) -> dict[str, Any]:
    plain: dict[str, Any] = OmegaConf.to_container(cfg, resolve=True)  # type: ignore[assignment]
    device = resolve_device(plain["trainer"])
    apply_env(device.env)
    student = load_student(plain["ckpt"], weights=plain["weights"])
    out_dir = Path(plain["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    run = _evaluate_detector if detection_tasks(student.model) else _compare_with_teachers
    result = run(student, plain, torch.device(device.accelerator), out_dir)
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
            for images in IMAGE_FOLDERS:
                if (out_dir / images).is_dir():
                    logger.experiment.log_artifacts(logger.run_id, str(out_dir / images), images)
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
