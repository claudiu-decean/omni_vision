"""Run a detector over the val split: scores, an official nuScenes results file and BEV images."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from omni_vision.components import build
from omni_vision.core.boxes import DETECTION_CLASSES
from omni_vision.core.errors import ConfigError
from omni_vision.core.types import META, Batch
from omni_vision.eval.files import remove_old_files
from omni_vision.models.omni import OmniModel
from omni_vision.tasks.detect_3d import Detect3DTask
from omni_vision.tasks.labels import labeled_boxes
from omni_vision.utils.bev_image import draw_bev

MAX_BOXES = 500  # per sample, a rule of the benchmark
SENSORS = {
    "use_camera": True,
    "use_lidar": False,
    "use_radar": False,
    "use_map": False,
    "use_external": True,  # the backbone was trained on other data
}


def detection_tasks(model: OmniModel) -> dict[str, Detect3DTask]:
    return {n: t for n, t in model.tasks.items() if isinstance(t, Detect3DTask)}


def _quaternion(yaw: float, rotation: Tensor) -> list[float]:
    """Scalar-first quaternion of a heading ``yaw`` in a frame with this ``[3, 3]`` rotation."""
    sin, cos = math.sin(yaw), math.cos(yaw)
    heading = torch.tensor([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]], dtype=torch.float64)
    m = rotation @ heading
    # The eigenvector of the largest eigenvalue, which has no special cases.
    (xx, xy, xz), (yx, yy, yz), (zx, zy, zz) = m.tolist()
    k = torch.tensor(
        [
            [xx + yy + zz, zy - yz, xz - zx, yx - xy],
            [zy - yz, xx - yy - zz, xy + yx, xz + zx],
            [xz - zx, xy + yx, yy - xx - zz, yz + zy],
            [yx - xy, xz + zx, yz + zy, zz - xx - yy],
        ],
        dtype=torch.float64,
    )
    q = torch.linalg.eigh(k).eigenvectors[:, -1]
    return [float(v) for v in (q if q[0] >= 0 else -q)]


def to_nuscenes(found: Mapping[str, Tensor], meta: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The detections of one sample as entries of a results file, in the global frame."""
    pose = torch.tensor(meta["global_from_ego"], dtype=torch.float64)
    rotation, translation = pose[:3, :3], pose[:3, 3]
    best = found["scores"].cpu().argsort(descending=True)[:MAX_BOXES]
    boxes = found["boxes"].cpu().double()[best]
    centers = boxes[:, :3] @ rotation.T + translation
    flat = torch.cat([boxes[:, 7:9], torch.zeros(len(boxes), 1, dtype=torch.float64)], dim=1)
    velocities = (flat @ rotation.T)[:, :2]
    return [
        {
            "sample_token": meta["sample_token"],
            "translation": center.tolist(),
            "size": box[3:6].tolist(),
            "rotation": _quaternion(float(box[6]), rotation),
            "velocity": velocity.tolist(),
            "detection_name": DETECTION_CLASSES[int(label)],
            "detection_score": float(score),
            "attribute_name": "",  # not predicted
        }
        for center, box, velocity, label, score in zip(
            centers,
            boxes,
            velocities,
            found["labels"].cpu()[best],
            found["scores"].cpu()[best],
            strict=True,
        )
    ]


def _to_device(batch: Batch, device: torch.device) -> Batch:
    def move(value: Any) -> Any:
        if isinstance(value, Tensor):
            return value.to(device)
        return [move(v) for v in value] if isinstance(value, list) else value

    return {k: v if k == META else move(v) for k, v in batch.items()}


@torch.no_grad()
def evaluate_detector(
    model: OmniModel,
    batches: Iterable[Batch],
    device: torch.device,
    *,
    bev_samples: int = 0,
    bev_score: float = 0.3,
    out_dir: Path,
) -> dict[str, Any]:
    """Scores of each detection task. Its results go to ``out_dir/results_<task>.json``, and its
    BEV images, with the detections from ``bev_score`` on, to ``out_dir/bev``."""
    model = model.to(device).eval()
    tasks = detection_tasks(model)
    metrics = {name: build("metric", {"name": "nuscenes_detection"}) for name in tasks}
    results: dict[str, dict[str, Any]] = {name: {} for name in tasks}
    remove_old_files(out_dir)
    samples = 0
    for batch in batches:
        metas = batch[META]
        moved = _to_device(batch, device)
        outputs = model(moved, tasks=tasks)
        for name, task in tasks.items():
            truth = [
                {"boxes": boxes, "labels": labels}
                for boxes, labels in labeled_boxes(moved, name, task.num_classes)
            ]
            found = task.detections(outputs[name])
            metrics[name].update(found, truth)
            for j, (one, real, meta) in enumerate(zip(found, truth, metas, strict=True)):
                results[name][meta["sample_token"]] = to_nuscenes(one, meta)
                if samples + j < bev_samples:
                    (out_dir / "bev").mkdir(parents=True, exist_ok=True)
                    shown = {k: v[one["scores"] >= bev_score] for k, v in one.items()}
                    image = draw_bev(shown, real, task.pc_range)
                    image.save(out_dir / "bev" / f"{samples + j:03d}-{name}.png")
        samples += len(metas)
    if not samples:
        raise ConfigError("there are no validation samples to evaluate; see data.val_split")
    for name, entries in results.items():
        path = out_dir / f"results_{name}.json"
        path.write_text(json.dumps({"meta": SENSORS, "results": entries}))
    return {
        "samples": samples,
        "detection": {
            name: {k: float(v) for k, v in metric.compute().items()}
            for name, metric in metrics.items()
        },
    }
