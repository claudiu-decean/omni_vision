"""Run a student and its teachers over the val split and compare them (AC7.1-AC7.3)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from omni_vision.core.errors import ConfigError
from omni_vision.core.types import IMAGE, META, Batch
from omni_vision.eval.files import remove_old_files
from omni_vision.eval.zero_shot import Prediction, ZeroShot, summarize
from omni_vision.models.omni import OmniModel
from omni_vision.tasks.base import Task
from omni_vision.teachers.base import TeacherProvider
from omni_vision.utils.pca import pca_panel

Pairs = dict[str, tuple[list[Prediction], list[Prediction]]]  # set -> (student, teacher)


@torch.no_grad()
def evaluate(
    model: OmniModel,
    teachers: nn.ModuleDict,
    batches: Iterable[Batch],
    device: torch.device,
    *,
    zero_shot: Mapping[str, ZeroShot] | None = None,
    text_teacher: str | None = None,
    pca_samples: int = 0,
    out_dir: Path,
) -> dict[str, Any]:
    """Metrics averaged over images. PCA images go to ``out_dir/pca``."""
    model = model.to(device).eval()
    provider = TeacherProvider(teachers.to(device))
    tasks = {n: cast(Task, t) for n, t in model.tasks.items()}
    tasks = {n: t for n, t in tasks.items() if t.teacher is not None}
    if not tasks:
        raise ConfigError(
            "cli.eval compares a model with its teachers, but no task with a teacher exists"
        )
    remove_old_files(out_dir)
    sums: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    pairs: Pairs = {name: ([], []) for name in zero_shot or {}}
    metas: list[dict[str, str]] = []
    for batch in batches:
        image = batch[IMAGE].to(device)
        inputs = {IMAGE: image}
        # Other tasks may need inputs that are not prepared here, so only these heads run.
        targets, outputs = provider(inputs), model(inputs, tasks=tasks)
        for name, task in tasks.items():
            teacher = str(task.teacher)
            for metric, value in task.metrics(outputs[name], targets[teacher]).items():
                sums[teacher][metric] += float(value) * len(image)
            for j in range(min(len(image), pca_samples - len(metas))):
                one = slice(j, j + 1)
                panel = pca_panel(
                    image[one], targets[teacher]["dense"][one], outputs[name]["dense"][one]
                )
                (out_dir / "pca").mkdir(parents=True, exist_ok=True)
                panel.save(out_dir / "pca" / f"{len(metas) + j:03d}-{teacher}.png")
            if teacher == text_teacher:
                for key, classify in (zero_shot or {}).items():
                    pairs[key][0].extend(classify(outputs[name]["summary"]))
                    pairs[key][1].extend(classify(targets[teacher]["summary"]))
        metas += batch[META]
    return {
        "images": len(metas),
        "agreement": {
            t: {m: total / len(metas) for m, total in metrics.items()}
            for t, metrics in sums.items()
        },
        "zero_shot": {key: summarize(*pair) for key, pair in pairs.items()},
        "predictions": [
            {
                "sample_token": meta["sample_token"],
                "camera": meta["camera"],
                **{
                    key: {"student": asdict(s[i]), "teacher": asdict(t[i])}
                    for key, (s, t) in pairs.items()
                },
            }
            for i, meta in enumerate(metas)
        ],
    }
