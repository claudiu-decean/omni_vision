"""Write tests/reference/nuscenes_metric.json: random boxes and their scores by nuscenes-devkit.

The devkit needs numpy<2, so it runs in its own environment:
    uv run --isolated --no-project --python 3.12 --with nuscenes-devkit==1.2.0 \
        python scripts/make_metric_reference.py

This mirrors ``DetectionEval.evaluate`` without the nuScenes tables. The data has no attributes, so
none is ever right.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
from nuscenes.eval.common.config import config_factory  # type: ignore[import-not-found]
from nuscenes.eval.common.data_classes import EvalBoxes  # type: ignore[import-not-found]
from nuscenes.eval.detection.algo import (  # type: ignore[import-not-found]
    accumulate,
    calc_ap,
    calc_tp,
)
from nuscenes.eval.detection.constants import TP_METRICS  # type: ignore[import-not-found]
from nuscenes.eval.detection.data_classes import (  # type: ignore[import-not-found]
    DetectionBox,
    DetectionMetricDataList,
    DetectionMetrics,
)
from pyquaternion import Quaternion  # type: ignore[import-not-found]

OUT = Path(__file__).resolve().parents[1] / "tests" / "reference" / "nuscenes_metric.json"
CLASSES = (
    "car",
    "truck",
    "bus",
    "trailer",
    "construction_vehicle",
    "pedestrian",
    "motorcycle",
    "bicycle",
    "traffic_cone",
    "barrier",
)
BUS = 2  # never found
Row = list[float | None]


def make(rng: np.random.Generator) -> list[dict[str, list[Any]]]:
    """Samples with labeled boxes ``x .. vy`` and detections near them, or anywhere."""
    samples: list[dict[str, list[Any]]] = []
    for _ in range(28):
        n = int(rng.integers(0, 14))
        labels = [int(c) for c in rng.choice([0, 0, 1, 2, 4, 5, 5, 6, 7, 8, 8, 9, 9], n)]
        boxes = np.concatenate(
            [
                rng.uniform(-45, 45, (n, 2)),
                rng.uniform(0, 2, (n, 1)),
                rng.uniform(0.5, 5, (n, 3)),
                rng.uniform(-np.pi, np.pi, (n, 1)),
                rng.uniform(-8, 8, (n, 2)),
            ],
            axis=1,
        )
        found, classes, scores = [], [], []
        for box, label in zip(boxes, labels, strict=True):
            for _ in range(0 if label == BUS else int(rng.integers(0, 3))):
                noise = rng.normal(0, [0.8, 0.8, 0.3, 0.2, 0.2, 0.2, 0.5, 1, 1])
                near = box + noise
                near[3:6] = np.maximum(near[3:6], 0.2)
                found.append(near)
                classes.append(label if rng.random() < 0.9 else 0)
                scores.append(rng.uniform(0.2, 1))
        for _ in range(int(rng.integers(0, 6))):
            low = [-50, -50, 0, 0.5, 0.5, 0.5, -3, -5, -5]
            found.append(rng.uniform(low, [50, 50, 2, 5, 5, 5, 3, 5, 5]))
            classes.append(int(rng.integers(0, 10)))
            scores.append(rng.uniform(0.01, 0.6))
        known = rng.random(n) < 0.8
        rows: list[Row] = [[round(float(v), 3) for v in box] for box in boxes]
        for row, has_velocity in zip(rows, known, strict=True):
            if not has_velocity:
                row[7:] = [None, None]
        samples.append(
            {
                "boxes": rows,
                "labels": labels,
                "found": [[round(float(v), 3) for v in box] for box in found],
                "classes": classes,
                "scores": [round(float(s), 2) for s in scores],  # some are equal
            }
        )
    return samples


def boxes_of(samples: list[dict[str, list[Any]]], which: str, ranges: dict[str, float]) -> Any:
    out = EvalBoxes()
    for i, sample in enumerate(samples):
        truth = which == "truth"
        rows, labels = (
            sample["boxes" if truth else "found"],
            sample["labels" if truth else "classes"],
        )
        scores = [-1.0] * len(rows) if truth else sample["scores"]
        boxes = [
            DetectionBox(
                sample_token=str(i),
                translation=tuple(row[:3]),
                size=tuple(row[3:6]),
                rotation=tuple(Quaternion(axis=[0, 0, 1], radians=row[6]).elements),
                velocity=tuple(np.nan if v is None else v for v in row[7:]),
                ego_translation=tuple(row[:3]),
                detection_name=CLASSES[label],
                detection_score=float(score),
                attribute_name="",
            )
            for row, label, score in zip(rows, labels, scores, strict=True)
        ]
        out.add_boxes(str(i), [b for b in boxes if b.ego_dist < ranges[b.detection_name]])
    return out


def main() -> None:
    cfg = config_factory("detection_cvpr_2019")
    samples = make(np.random.default_rng(0))
    truth = boxes_of(samples, "truth", cfg.class_range)
    found = boxes_of(samples, "found", cfg.class_range)
    metrics = DetectionMetrics(cfg)
    data = DetectionMetricDataList()
    for name in CLASSES:
        for th in cfg.dist_ths:
            data.set(name, th, accumulate(truth, found, name, cfg.dist_fcn_callable, th))
            metrics.add_label_ap(
                name, th, calc_ap(data[(name, th)], cfg.min_recall, cfg.min_precision)
            )
        for metric in TP_METRICS:
            undefined = {
                "traffic_cone": ["attr_err", "vel_err", "orient_err"],
                "barrier": ["attr_err", "vel_err"],
            }
            if metric in undefined.get(name, []):
                error = np.nan
            else:
                error = calc_tp(data[(name, cfg.dist_th_tp)], cfg.min_recall, metric)
            metrics.add_label_tp(name, metric, error)
    errors = metrics.tp_errors
    expected = {
        "mAP": metrics.mean_ap,
        "NDS": metrics.nd_score,
        "mATE": errors["trans_err"],
        "mASE": errors["scale_err"],
        "mAOE": errors["orient_err"],
        "mAVE": errors["vel_err"],
        "mAAE": errors["attr_err"],
        **{f"AP_{name}": ap for name, ap in metrics.mean_dist_aps.items()},
    }
    expected = {k: float(v) for k, v in expected.items()}
    OUT.write_text(
        json.dumps({"expected": expected, "samples": samples}, separators=(",", ":")) + "\n"
    )
    print(json.dumps(expected, indent=1))


if __name__ == "__main__":
    main()
