import math

import pytest
import torch

from omni_vision.core.registry import build
from omni_vision.losses import cosine_distance, smooth_l1
from omni_vision.losses.weighting import FixedWeighting, UncertaintyWeighting


def test_cosine_and_smooth_l1_losses_known_values() -> None:  # TC17
    a = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    b = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    # rows: identical (distance 0) and orthogonal (distance 1) -> mean 0.5
    assert cosine_distance(a, b).item() == pytest.approx(0.5)
    assert cosine_distance(a, -a).item() == pytest.approx(2.0)
    # dense: cosine along channel dim 1, mean over every location
    da = torch.tensor([1.0, 0.0]).view(1, 2, 1, 1).expand(1, 2, 2, 2)
    assert cosine_distance(da, da, dim=1).item() == pytest.approx(0.0, abs=1e-6)

    # smooth L1 (beta=1): |d|<1 -> 0.5 d^2, else |d| - 0.5
    x = torch.tensor([0.0, 0.0])
    y = torch.tensor([0.5, 3.0])
    assert smooth_l1(x, y).item() == pytest.approx((0.125 + 2.5) / 2)


def test_fixed_weighting_is_weighted_sum() -> None:
    w = FixedWeighting(weights={"a": 2.0, "b": 0.5})
    total = w({"a": torch.tensor(1.0), "b": torch.tensor(4.0)})
    assert total.item() == pytest.approx(4.0)
    assert w.effective_weights() == {"a": 2.0, "b": 0.5}
    assert list(w.parameters()) == []


def test_weighting_rejects_unknown_or_missing_task() -> None:
    w = FixedWeighting(weights={"a": 1.0})
    with pytest.raises(KeyError, match="b"):
        w({"a": torch.tensor(1.0), "b": torch.tensor(1.0)})
    with pytest.raises(KeyError, match="a"):
        w({})


def test_uncertainty_weighting_learnable_and_positive() -> None:  # TC18
    w = UncertaintyWeighting(weights={"a": 1.0, "b": 1.0})
    params = list(w.parameters())
    assert params
    assert all(p.requires_grad for p in params)
    # starts as the plain weighted sum (log-variances 0)
    losses = {"a": torch.tensor(2.0), "b": torch.tensor(3.0)}
    assert w(losses).item() == pytest.approx(5.0)

    opt = torch.optim.SGD(w.parameters(), lr=0.5)
    before = {k: v.detach().clone() for k, v in w.named_parameters()}
    for _ in range(5):
        opt.zero_grad()
        w(losses).backward()
        opt.step()
    after = dict(w.named_parameters())
    assert any(not torch.equal(before[k], after[k]) for k in before)

    with torch.no_grad():
        w.log_vars.fill_(50.0)
    eff = w.effective_weights()
    assert all(v > 0 and math.isfinite(v) for v in eff.values())


def test_weightings_built_from_registry() -> None:
    w = build("loss", {"name": "uncertainty"}, weights={"a": 1.0})
    assert isinstance(w, UncertaintyWeighting)
    assert isinstance(build("loss", {"name": "fixed"}, weights={"a": 1.0}), FixedWeighting)
