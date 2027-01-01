import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch

from omni_vision.components import build
from omni_vision.core.boxes import DETECTION_CLASSES

REFERENCE = Path(__file__).parents[1] / "reference" / "nuscenes_metric.json"
CAR, PEDESTRIAN, BARRIER = 0, 5, 9


def _boxes(rows: list[list[float | None]], dtype: torch.dtype) -> torch.Tensor:
    filled = [[math.nan if v is None else v for v in row] for row in rows]
    return torch.tensor(filled, dtype=dtype).view(-1, 9)


def _box(x: float = 0.0, y: float = 0.0, yaw: float = 0.0) -> list[float | None]:
    return [x, y, 1.0, 2.0, 4.0, 1.5, yaw, 0.0, 0.0]


def _sample(
    truth: list[tuple[int, Any]], found: list[tuple[int, float, Any]], dtype: Any = torch.float64
) -> tuple[dict[str, Any], dict[str, Any]]:
    detections = {
        "labels": torch.tensor([c for c, _, _ in found], dtype=torch.long),
        "scores": torch.tensor([s for _, s, _ in found], dtype=dtype),
        "boxes": _boxes([b for _, _, b in found], dtype),
    }
    labels = torch.tensor([c for c, _ in truth], dtype=torch.long)
    return detections, {"labels": labels, "boxes": _boxes([b for _, b in truth], dtype)}


def from_reference(s: dict[str, Any], dtype: Any = torch.float64) -> tuple[Any, Any]:
    truth = list(zip(s["labels"], s["boxes"], strict=True))
    return _sample(truth, list(zip(s["classes"], s["scores"], s["found"], strict=True)), dtype)


def _metric(*samples: tuple[dict[str, Any], dict[str, Any]], batch: int = 1) -> dict[str, float]:
    metric = build("metric", {"name": "nuscenes_detection"})
    for i in range(0, len(samples), batch):
        part = samples[i : i + batch]
        metric.update([found for found, _ in part], [truth for _, truth in part])
    return {k: float(v) for k, v in metric.compute().items()}


@pytest.mark.parametrize(("dtype", "tolerance"), [(torch.float64, 1e-6), (torch.float32, 1e-5)])
def test_metrics_match_devkit_reference(dtype: torch.dtype, tolerance: float) -> None:  # TC40
    reference = json.loads(REFERENCE.read_text())
    samples = [from_reference(s, dtype) for s in reference["samples"]]
    values = _metric(*samples, batch=3)
    assert set(values) == set(reference["expected"])
    for key, expected in reference["expected"].items():
        assert values[key] == pytest.approx(expected, abs=tolerance), key


def test_metric_no_predictions_no_ground_truth_and_ranges() -> None:  # TC41
    for samples in (
        [_sample([], [])],
        [_sample([(CAR, _box())], [])],
        [_sample([], [(CAR, 0.9, _box())])],
    ):
        values = _metric(*samples)
        assert values["mAP"] == values["NDS"] == 0.0
        assert all(values[k] == 1.0 for k in ("mATE", "mASE", "mAOE", "mAVE", "mAAE"))
    # A labeled box out of its class range is not missed, and a detection there is not wrong.
    for label, limit in ((CAR, 50), (PEDESTRIAN, 40), (BARRIER, 30)):
        truth = [(label, _box(1.0)), (label, _box(0.0, limit + 0.1))]
        found = [(label, 0.9, _box(limit + 0.1)), (label, 0.5, _box(1.0))]
        name = f"AP_{DETECTION_CLASSES[label]}"
        assert _metric(_sample(truth, found))[name] == pytest.approx(1.0)
        beyond = [(label, _box(1.0)), (label, _box(0.0, limit - 0.1))]
        assert _metric(_sample(beyond, found))[name] < 0.6


def test_a_perfect_detector_has_the_best_scores() -> None:
    every = [(c, _box(3.0 * c)) for c in range(len(DETECTION_CLASSES))]
    values = _metric(_sample(every, [(c, 0.9, b) for c, b in every]))
    assert values["mAP"] == pytest.approx(1.0)
    assert values["NDS"] == pytest.approx(0.9)  # the attributes are not known
    assert values["mAAE"] == 1.0


def test_a_box_is_found_once_and_only_in_its_own_sample() -> None:
    once = [(CAR, 0.9, _box(0.1))]
    twice = [*once, (CAR, 0.8, _box(0.2))]
    # The second one is wrong, which only lowers the precision at the highest recall.
    assert _metric(_sample([(CAR, _box())], twice))["AP_car"] == pytest.approx(1.0, abs=0.01)
    assert _metric(_sample([(CAR, _box()), (CAR, _box(9.0))], twice))["AP_car"] < 0.5
    other = _metric(_sample([(CAR, _box())], []), _sample([], once))
    assert other["AP_car"] == 0.0


def test_a_barrier_may_face_either_way() -> None:
    for label, error in ((BARRIER, 0.0), (CAR, math.pi)):
        values = _metric(_sample([(label, _box())], [(label, 0.9, _box(yaw=math.pi))]))
        # The mean over the nine classes with a heading, which is 1 for those that are missing.
        assert values["mAOE"] == pytest.approx((8 + error) / 9)


def test_errors_count_only_from_a_tenth_of_the_boxes_on() -> None:
    truth = [(CAR, _box(2.0 * i)) for i in range(20)]
    for found, error in ((2, 1.0), (3, 0.0)):
        sample = _sample(truth, [(CAR, 0.9, box) for _, box in truth[:found]])
        assert _metric(sample)["mATE"] == pytest.approx((9 + error) / 10)
    # 11 % is the first recall that counts.
    many = [(CAR, _box(3.0 * (i % 10), 3.0 * (i // 10))) for i in range(100)]
    sample = _sample(many, [(CAR, 0.9, box) for _, box in many[:11]])
    assert _metric(sample)["mATE"] == pytest.approx(0.9)


def test_calling_the_metric_is_the_same_as_updating_it() -> None:
    samples = [from_reference(s) for s in json.loads(REFERENCE.read_text())["samples"]]
    metric = build("metric", {"name": "nuscenes_detection"})
    for found, truth in samples:
        metric([found], [truth])
    assert {k: float(v) for k, v in metric.compute().items()} == pytest.approx(_metric(*samples))


def test_a_score_that_is_not_a_number_is_refused() -> None:
    with pytest.raises(ValueError, match="scores of the detections are not finite"):
        _metric(_sample([(CAR, _box())], [(CAR, math.nan, _box())]))


def test_samples_stay_apart_in_half_precision() -> None:
    metric = build("metric", {"name": "nuscenes_detection"})
    for i in range(600):  # bfloat16 cannot tell 512 from 513
        here = [] if i % 2 else [(CAR, _box())]
        elsewhere = [(CAR, 0.9, _box())] if i % 2 else []
        found, truth = _sample(here, elsewhere, torch.bfloat16)
        metric.update([found], [truth])
    assert float(metric.compute()["AP_car"]) == 0.0


def test_reset_starts_over() -> None:
    metric = build("metric", {"name": "nuscenes_detection"})
    good, bad = (_sample([(CAR, _box())], [(CAR, 0.9, _box(x))]) for x in (0.0, 9.0))
    metric.update([bad[0]], [bad[1]])
    assert float(metric.compute()["AP_car"]) == 0.0
    metric.reset()
    metric.update([good[0]], [good[1]])
    assert float(metric.compute()["AP_car"]) == pytest.approx(1.0)
    assert not metric.state_dict()
