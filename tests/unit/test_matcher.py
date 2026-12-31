import math
from typing import Any

import pytest
import torch
from torch import Tensor

from omni_vision.components import build
from omni_vision.core.boxes import encode_boxes


def _matcher(**kw: Any) -> Any:
    return build("matcher", {"name": "hungarian_3d", **kw})


def _boxes(*x: float, velocity: float = 0.0) -> Tensor:
    rows = [[v, 0.0, 0.0, 2.0, 4.0, 1.5, 0.3, velocity, velocity] for v in x]
    return encode_boxes(torch.tensor(rows).view(-1, 9))


def test_hungarian_known_assignment_and_masked_velocity() -> None:  # TC31
    predicted = _boxes(0.0, 10.0, 500.0)
    scores = torch.zeros(3, 2)
    # Query 0 is the closest to both; giving it to the first box would cost more in total.
    truth = _boxes(4.0, 1.0, velocity=math.nan)
    queries, objects = _matcher()(scores, predicted, torch.tensor([0, 0]), truth)
    assert dict(zip(queries.tolist(), objects.tolist(), strict=True)) == {0: 1, 1: 0}
    assert queries.dtype == objects.dtype == torch.long


def test_the_class_decides_between_equal_boxes() -> None:
    scores = torch.tensor([[-2.0, 3.0], [3.0, -2.0]])
    queries, objects = _matcher()(scores, _boxes(5, 5), torch.tensor([0, 1]), _boxes(5, 5))
    assert dict(zip(queries.tolist(), objects.tolist(), strict=True)) == {0: 1, 1: 0}


def test_the_cost_is_the_weighted_focal_and_l1_cost() -> None:
    p = 0.3
    logit = math.log(p / (1 - p))
    predicted, truth = _boxes(1.0, velocity=9.0), _boxes(3.0)
    predicted[0, 6] += 0.5  # sin yaw
    cost = _matcher(class_weight=3.0, box_weight=0.5).cost(
        torch.tensor([[9.0, logit]]), predicted, torch.tensor([1]), truth
    )
    focal = -0.25 * (1 - p) ** 2 * math.log(p) + 0.75 * p**2 * math.log(1 - p)
    assert cost.shape == (1, 1)
    assert float(cost) == pytest.approx(3.0 * focal + 0.5 * (2.0 + 0.5), abs=1e-5)


def test_extreme_scores_have_a_finite_cost() -> None:
    scores = torch.tensor([[200.0], [-200.0]])
    assert _matcher().cost(scores, _boxes(0, 1), torch.tensor([0]), _boxes(0)).isfinite().all()


@pytest.mark.parametrize(("queries", "objects"), [(3, 0), (2, 5), (0, 2)])
def test_every_object_or_every_query_is_matched_once(queries: int, objects: int) -> None:
    scores = torch.zeros(queries, 1)
    labels = torch.zeros(objects, dtype=torch.long)
    a, b = _matcher()(scores, _boxes(*range(queries)), labels, _boxes(*range(objects)))
    assert len(a) == len(b) == min(queries, objects)
    assert len(set(a.tolist())) == len(set(b.tolist())) == len(a)


def test_predictions_that_are_not_finite_are_reported() -> None:
    predicted = _boxes(0.0)
    predicted[0, 0] = math.nan
    with pytest.raises(ValueError, match="not finite"):
        _matcher()(torch.zeros(1, 1), predicted, torch.tensor([0]), _boxes(0.0))
