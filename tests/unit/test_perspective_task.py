"""The task ``perspective_3d``: its head, its loss and what it trains."""

import logging
import math
from typing import Any

import pytest
import torch
from torch import Tensor

from omni_vision.cli.train import resolve_run_config, warn_about_frozen_encoder
from omni_vision.components import build
from omni_vision.config import compose
from omni_vision.core.errors import ConfigError
from omni_vision.core.types import Features
from omni_vision.data.datamodule import collate
from omni_vision.data.synthetic_multiview import SyntheticMultiviewDataset
from omni_vision.models.detection.perspective import CameraBoxes
from omni_vision.models.omni import build_model
from omni_vision.training.module import OmniLightningModule

DETECTOR = [
    "experiment=bevformer_v2",
    "model.encoders.image.model_name=convnext_atto",
    "model.encoders.image.pretrained=false",
    "model.neck.out_channels=16",
    "model/bev_encoder=ipm",
    "model.bev_encoder.out_channels=16",
    "model.bev_encoder.bev_size=[6,6]",
    "tasks.detect_3d.num_classes=3",
    "tasks.detect_3d.head.num_queries=5",
    "tasks.detect_3d.head.num_layers=1",
    "tasks.perspective.num_classes=3",
    "data=synthetic_multiview",
    "data.history=[]",
    "trainer=cpu",
    "logger=none",
]


def _task(strides: tuple[int, ...] = (8, 16), **kw: Any) -> Any:
    torch.manual_seed(0)
    cfg = {"name": "perspective_3d", "num_classes": 3, "extent_limits": [48], **kw}
    return build("task", cfg, task_name="extra", in_channels=8, level_strides=strides)


def _module(*changes: str) -> OmniLightningModule:
    torch.manual_seed(0)
    plain, _ = resolve_run_config(compose([*DETECTOR, *changes]))
    return OmniLightningModule(plain)


def _batch(size: int = 2) -> dict[str, Any]:
    data = SyntheticMultiviewDataset(history=[], num_train=size)
    return dict(collate([data[i] for i in range(size)]))


def _focal(logit: float, found: bool) -> float:
    p = 1 / (1 + math.exp(-logit))
    hit, miss = -0.25 * (1 - p) ** 2 * math.log(p), -0.75 * p**2 * math.log(1 - p)
    return hit if found else miss


def _out() -> dict[str, Tensor]:
    """One image with three points 8 px apart on one level."""
    return {
        "logits": torch.tensor([[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]]]),
        "boxes": torch.zeros(1, 3, 10),
        "centerness": torch.tensor([[0.0, 1.0, 0.0]]),
        "points": torch.tensor([[4.0, 4.0], [12.0, 4.0], [60.0, 4.0]]),
        "strides": torch.tensor([8, 8, 8]),
        "levels": torch.tensor([0, 0, 0]),
    }


def _target(velocity: float = 2.0) -> list[CameraBoxes]:
    code = [3.0, 0.5, 0.5, 0.0, 0.0, 1.0, velocity, 0.0]
    return [
        CameraBoxes(
            labels=torch.tensor([1]),
            centers=torch.tensor([[12.0, 4.0]]),
            extents=torch.tensor([10.0]),
            boxes=torch.tensor([code]),
        )
    ]


def test_the_loss_has_the_known_value() -> None:
    got = _task(class_weight=2.0, box_weight=0.5, velocity_weight=0.1).loss(_out(), _target())
    # The first two points learn the box; their centers are 1 and 0 cells away.
    logits = [1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0]
    cls = sum(_focal(x, found=i in (1, 4)) for i, x in enumerate(logits)) / 2
    box = ((1 + 5 + 0.1 * 2) + (5 + 0.1 * 2)) / 2
    # A logit of 0 costs log(2) whatever the center-ness is; that of the second point is 1.
    first, second = math.log(2), math.log(1 + math.exp(-1.0))
    expected = {"cls": cls, "box": box, "centerness": (first + second) / 2}
    for name, value in expected.items():
        assert float(got[name]) == pytest.approx(value, abs=1e-5), name
    total = 2 * cls + 0.5 * box + expected["centerness"]
    assert float(got["loss"]) == pytest.approx(total, abs=1e-5)


def test_an_unknown_velocity_is_not_trained() -> None:
    out = {**_out(), "boxes": torch.ones(1, 3, 10, requires_grad=True)}
    loss = _task().loss(out, _target(velocity=math.nan))["loss"]
    loss.backward()
    grad = out["boxes"].grad
    assert loss.isfinite()
    assert grad is not None
    assert grad.isfinite().all()
    assert not grad[..., 8].any()
    assert grad[0, 1, 2] != 0


def test_without_boxes_every_parameter_still_gets_a_gradient() -> None:
    task = _task()
    levels = [torch.rand(2, 8, 8, 12), torch.rand(2, 8, 4, 6)]
    f = Features(dense=levels[1], summary=torch.zeros(2, 8), levels=levels)
    nothing = CameraBoxes(
        torch.zeros(0, dtype=torch.long), torch.zeros(0, 2), torch.zeros(0), torch.zeros(0, 8)
    )
    parts = task.loss(task(f), [nothing, nothing])
    parts["loss"].backward()
    assert not parts["box"].detach().any()
    assert not parts["centerness"].detach().any()
    assert not [n for n, p in task.named_parameters() if p.grad is None]


def test_the_outputs_belong_to_the_points() -> None:
    """A change in one feature cell moves the outputs at that cell the most."""
    task = _task(num_convs=1).eval()
    levels = [torch.rand(1, 8, 8, 12), torch.rand(1, 8, 4, 6)]

    def out() -> dict[str, Tensor]:
        f = Features(dense=levels[1], summary=torch.zeros(1, 8), levels=levels)
        return dict(task(f))

    before = out()
    assert before["points"].shape == (8 * 12 + 4 * 6, 2)
    assert torch.allclose(before["boxes"][..., 2], torch.tensor(3.0), atol=0.5)
    for level, stride, row, column in ((0, 8, 2, 7), (1, 16, 3, 1)):
        levels[level][0, :, row, column] += 50.0
        after = out()
        for name in ("logits", "boxes", "centerness"):
            change = (after[name] - before[name]).abs().view(1, len(before["points"]), -1).sum(-1)
            point = int(change.argmax())
            assert int(before["levels"][point]) == level
            assert int(before["strides"][point]) == stride
            cell = (before["points"][point] + 0.5) / stride - 0.5
            # Two 3x3 convolutions carry it at most two cells.
            assert (cell - torch.tensor([column, row])).abs().max() <= 2, name
        levels[level][0, :, row, column] -= 50.0


def test_targets_follow_the_order_of_the_images() -> None:
    module = _module()
    batch = _batch()
    task: Any = module.model.tasks["perspective"]
    both = task.targets(batch, {})
    second = task.targets({k: v[1:] for k, v in batch.items()}, {})
    assert len(both) == 2 * batch["image"].shape[2]
    for a, b in zip(both[len(second) :], second, strict=True):
        assert torch.equal(a.boxes, b.boxes)
    assert sum(len(c.labels) for c in second) > 0
    # Only the current frame counts, which is the last one.
    earlier = torch.cat([batch["ego2img"] * 2, batch["ego2img"]], 1)
    for a, b in zip(task.targets({**batch, "ego2img": earlier}, {}), both, strict=True):
        assert torch.equal(a.boxes, b.boxes)


def test_total_is_weighted_bev_plus_perspective_and_logged() -> None:  # TC30
    module = _module("tasks.detect_3d.weight=0.5", "tasks.perspective.weight=3.0").eval()
    total, logs = module.compute_losses(_batch(), "train")
    bev, extra = (logs[f"train/{name}/loss"] for name in ("detect_3d", "perspective"))
    torch.testing.assert_close(total.detach(), 0.5 * bev + 3.0 * extra)
    assert {"cls", "box", "centerness", "loss"} == {
        k.removeprefix("train/perspective/") for k in logs if "perspective" in k
    }


@pytest.mark.parametrize("frozen", [False, True])
def test_perspective_gradients_reach_encoder_only_if_trainable(
    frozen: bool, caplog: pytest.LogCaptureFixture
) -> None:  # TC32
    module = _module("freeze=[encoders.image]" if frozen else "freeze=[]")
    batch = _batch()
    task: Any = module.model.tasks["perspective"]
    loss = task.loss(
        module.model(batch, tasks=["perspective"])["perspective"], task.targets(batch, {})
    )
    loss["loss"].backward()
    grads = [p.grad for p in module.model.encoders["image"].parameters()]
    assert any(g is not None and g.any() for g in grads) is not frozen
    assert any(p.grad is not None for p in module.model.neck.parameters())

    with caplog.at_level(logging.WARNING):
        warn_about_frozen_encoder(module.model)
    assert ("perspective supervision (tasks.perspective) cannot adapt it" in caplog.text) is frozen
    caplog.clear()
    del module.model.tasks["perspective"]
    warn_about_frozen_encoder(module.model)
    assert not caplog.records


def test_the_task_needs_a_bev_encoder_and_the_levels_of_the_neck() -> None:
    cfg = compose(DETECTOR)
    cfg.data.history = []
    tasks = {"extra": cfg.tasks.perspective}
    cfg.model.neck = {"name": "fpn_lite", "out_channels": 16}
    with pytest.raises(ConfigError, match=r"model\.neck.*'fpn_lite'.*level_strides"):
        build_model(cfg.model, tasks, {})
    cfg.model.bev_encoder = None
    with pytest.raises(ConfigError, match=r"tasks\.extra: 'perspective_3d' needs model\.bev_enc"):
        build_model(cfg.model, tasks, {})


@pytest.mark.parametrize(
    ("limit", "learns"), [(48, [True, False, False]), (5, [False, True, False])]
)
def test_the_task_uses_its_extent_limits(limit: float, learns: list[bool]) -> None:
    """The box has an extent of 10 px; the second point is on the level of the larger boxes."""
    centerness = torch.zeros(1, 3, requires_grad=True)
    out = {**_out(), "levels": torch.tensor([0, 1, 0]), "centerness": centerness}
    _task(extent_limits=[limit]).loss(out, _target())["centerness"].backward()
    assert centerness.grad is not None
    assert centerness.grad[0].ne(0).tolist() == learns


def test_a_new_head_finds_almost_nothing() -> None:
    task = _task()
    levels = [torch.rand(1, 8, 8, 12), torch.rand(1, 8, 4, 6)]
    f = Features(dense=levels[1], summary=torch.zeros(1, 8), levels=levels)
    assert float(task(f)["logits"].detach().sigmoid().max()) < 0.05


@pytest.mark.parametrize(
    "bad",
    [
        {"num_classes": 0},
        {"num_convs": 0},
        {"extent_limits": [48, 96]},
        {"box_weight": -1.0},
        {"class_weight": math.nan},
        {"velocity_weight": "high"},
    ],
)
def test_impossible_settings_are_named(bad: dict[str, Any]) -> None:
    with pytest.raises(ConfigError, match=rf"tasks\.extra\.{next(iter(bad))}"):
        _task(**bad)


def test_the_limits_must_ascend() -> None:
    for limits in ([96, 48], [48, 48]):
        with pytest.raises(ConfigError, match=r"extent_limits must be 2 ascending"):
            _task((8, 16, 32), extent_limits=limits)
