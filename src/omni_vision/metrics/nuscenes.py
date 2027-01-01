"""``nuscenes_detection``: mAP, NDS and the true-positive errors of the nuScenes benchmark.

Written after nuscenes-devkit 1.2.0 (Apache-2.0), ``eval/detection``, with its settings
``detection_cvpr_2019``. ``tests/reference/nuscenes_metric.json`` has the devkit's values.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torchmetrics import Metric

from omni_vision.core.boxes import BOX_DIM, DETECTION_CLASSES
from omni_vision.core.registry import register

Array = NDArray[Any]

# Boxes farther away than this from the car, in meters on the ground, are ignored.
CLASS_RANGE = {
    **dict.fromkeys(("car", "truck", "bus", "trailer", "construction_vehicle"), 50.0),
    **dict.fromkeys(("pedestrian", "motorcycle", "bicycle"), 40.0),
    **dict.fromkeys(("traffic_cone", "barrier"), 30.0),
}
THRESHOLDS = (0.5, 1.0, 2.0, 4.0)  # a detection is right if its center is closer than this, in m
ERROR_THRESHOLD = 2.0
MIN_RECALL = 0.1
MIN_PRECISION = 0.1
RECALLS = np.linspace(0, 1, 101)
FIRST = round(100 * MIN_RECALL) + 1  # of RECALLS that counts
AP_WEIGHT = 5
ERRORS = ("mATE", "mASE", "mAOE", "mAVE", "mAAE")  # center, size, heading, velocity, attribute
# What these classes do not have.
UNDEFINED = {"traffic_cone": ("mAOE", "mAVE", "mAAE"), "barrier": ("mAVE", "mAAE")}


@register("metric", "nuscenes_detection")
class NuScenesDetection(Metric):
    """Each ``update`` takes one entry per sample; the boxes are in the ego frame.

    detections: ``boxes [N, 9]``, ``scores [N]``, ``labels [N]``; targets: ``boxes``, ``labels``.

    Differences from the benchmark:

    - There are no attributes, such as "parked", in the data, so ``mAAE`` is always 1 and NDS at
      most 0.9.
    - The benchmark ignores bicycles and motorcycles in bicycle racks, which the data does not mark.
    - It measures in the world frame, which differs slightly where the car is tilted, and refuses
      more than 500 detections per sample.

    With several processes, each one needs at least one ``update``, and samples that a distributed
    sampler repeats count twice.
    """

    full_state_update = False
    higher_is_better = True
    detections: list[Tensor]  # rows of sample, label, score, box
    targets: list[Tensor]  # rows of sample, label, box

    def __init__(self) -> None:
        super().__init__()
        self.add_state("detections", default=[], dist_reduce_fx="cat")
        self.add_state("targets", default=[], dist_reduce_fx="cat")
        self.samples = 0  # never set back: calling the metric resets it before each batch

    def update(
        self, detections: Sequence[Mapping[str, Tensor]], targets: Sequence[Mapping[str, Tensor]]
    ) -> None:
        rank, processes = 0, 1
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            rank, processes = torch.distributed.get_rank(), torch.distributed.get_world_size()
        for found, truth in zip(detections, targets, strict=True):
            # Not used by any sample of another process.
            sample = self.samples * processes + rank
            self.samples += 1
            if not found["scores"].isfinite().all():
                raise ValueError(
                    "the scores of the detections are not finite. If this happens in "
                    "training, try a lower optim.lr or trainer.precision=32-true"
                )
            boxes = found["boxes"].detach()
            columns = [found["labels"], found["scores"].detach()]
            self.detections.append(_rows(sample, columns, boxes))
            self.targets.append(_rows(sample, [truth["labels"]], truth["boxes"]))

    def compute(self) -> dict[str, Tensor]:
        found, truth = _array(self.detections, 3), _array(self.targets, 2)
        precisions: dict[str, float] = {}
        errors: dict[str, list[float]] = {name: [] for name in ERRORS}
        for label, name in enumerate(DETECTION_CLASSES):
            ours = _of_class(found, label, CLASS_RANGE[name])
            theirs = _of_class(truth, label, CLASS_RANGE[name])
            # Of equal scores, the later one comes first, as in the devkit.
            ours = ours[np.argsort(ours[:, 2], kind="stable")[::-1]]
            distances = _distances(ours, theirs)
            curves = {limit: _match(len(ours), distances, limit) for limit in THRESHOLDS}
            precisions[name] = float(
                np.mean([_average_precision(m, len(theirs)) for m in curves.values()])
            )
            found_errors = _errors(ours, theirs, curves[ERROR_THRESHOLD], name)
            for key in ERRORS:
                if key not in UNDEFINED.get(name, ()):
                    errors[key].append(found_errors[key])
        mean_ap = float(np.mean(list(precisions.values())))
        means = {key: float(np.mean(values)) for key, values in errors.items()}
        scores = [max(0.0, 1.0 - error) for error in means.values()]
        nds = (AP_WEIGHT * mean_ap + sum(scores)) / (AP_WEIGHT + len(scores))
        values = {"mAP": mean_ap, "NDS": nds, **means}
        values.update({f"AP_{name}": ap for name, ap in precisions.items()})
        return {k: torch.tensor(v, device=self.device) for k, v in values.items()}


def _rows(sample: int, columns: Sequence[Tensor], boxes: Tensor) -> Tensor:
    boxes = boxes.to(torch.promote_types(boxes.dtype, torch.float32))  # half would round the sample
    first = torch.full((len(boxes), 1), sample, dtype=boxes.dtype, device=boxes.device)
    return torch.cat([first, *(c.to(boxes)[:, None] for c in columns), boxes], dim=1)


def _array(state: Tensor | list[Tensor], columns: int) -> Array:
    """The rows on the CPU. After a sync over the processes, the state is already one tensor."""
    if isinstance(state, list):
        state = torch.cat(state) if state else torch.zeros(0, columns + BOX_DIM)
    array: Array = state.cpu().double().numpy()
    return array


def _of_class(rows: Array, label: int, limit: float) -> Array:
    x, y = rows[:, -BOX_DIM], rows[:, 1 - BOX_DIM]
    kept: Array = rows[(rows[:, 1] == label) & (np.hypot(x, y) < limit)]
    return kept


def _distances(found: Array, truth: Array) -> list[tuple[Array, Array, Array]]:
    """For each sample: the rows of its detections and of its boxes, and their distances."""
    at = np.argsort(found[:, 0], kind="stable")  # keeps the order of the scores
    samples = found[at, 0]
    out = []
    for sample in np.unique(truth[:, 0]):
        ours = at[np.searchsorted(samples, sample) : np.searchsorted(samples, sample, "right")]
        theirs = np.flatnonzero(truth[:, 0] == sample)
        offsets = found[ours, None, -BOX_DIM : 2 - BOX_DIM] - truth[theirs, -BOX_DIM : 2 - BOX_DIM]
        out.append((ours, theirs, np.linalg.norm(offsets, axis=-1)))
    return out


def _match(detections: int, distances: list[tuple[Array, Array, Array]], limit: float) -> Array:
    """For each detection, from the best score on, the index of its labeled box or -1.

    It takes the closest box of its sample that is still free, if that is closer than ``limit``.
    """
    match = np.full(detections, -1)
    for ours, theirs, distance in distances:
        free = distance.copy()
        for i in np.flatnonzero(distance.min(axis=1) < limit):
            j = int(free[i].argmin())
            if free[i, j] < limit:
                match[ours[i]] = theirs[j]
                free[:, j] = np.inf
    return match


def _average_precision(match: Array, boxes: int) -> float:
    right = np.cumsum(match >= 0)
    if boxes == 0 or len(right) == 0 or right[-1] == 0:
        return 0.0
    precision = np.interp(RECALLS, right / boxes, right / np.arange(1, len(right) + 1), right=0)
    above = np.maximum(precision[FIRST:] - MIN_PRECISION, 0)
    return float(above.mean() / (1 - MIN_PRECISION))


def _errors(found: Array, truth: Array, match: Array, name: str) -> dict[str, float]:
    """The mean errors of the right detections, averaged over the recalls that were reached."""
    right = match >= 0
    if not right.any():
        return dict.fromkeys(ERRORS, 1.0)
    ours, theirs = found[right, -BOX_DIM:], truth[match[right], -BOX_DIM:]
    turn = np.pi if name == "barrier" else 2 * np.pi  # a barrier looks the same from behind
    smaller = np.minimum(ours[:, 3:6], theirs[:, 3:6]).prod(axis=1)
    volumes = ours[:, 3:6].prod(axis=1) + theirs[:, 3:6].prod(axis=1)
    values = {
        "mATE": np.linalg.norm(ours[:, :2] - theirs[:, :2], axis=1),
        "mASE": 1 - smaller / (volumes - smaller),
        "mAOE": np.abs((ours[:, 6] - theirs[:, 6] + turn / 2) % turn - turn / 2),
        "mAVE": np.linalg.norm(ours[:, 7:] - theirs[:, 7:], axis=1),
        "mAAE": np.full(len(ours), np.nan),
    }
    recall = np.cumsum(right) / len(truth)
    score = np.interp(RECALLS, recall, found[:, 2], right=0)
    last = np.flatnonzero(score)[-1] if score.any() else 0
    if last < FIRST:
        return dict.fromkeys(ERRORS, 1.0)
    known = found[right, 2][::-1]
    means = {}
    for key, value in values.items():
        curve = np.interp(score[::-1], known, _running_mean(value)[::-1])[::-1]
        means[key] = float(curve[FIRST : last + 1].mean())
    return means


def _running_mean(values: Array) -> Array:
    """Means of the first values, without unknown ones; 1 if all are unknown."""
    if np.isnan(values).all():
        return np.ones(len(values))
    count = np.cumsum(~np.isnan(values))
    mean: Array = np.nancumsum(values) / np.maximum(count, 1)
    return mean
