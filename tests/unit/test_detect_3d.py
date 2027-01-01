import math
from typing import Any

import pytest
import torch
from torch import Tensor

from omni_vision.components import build
from omni_vision.core.boxes import encode_boxes
from omni_vision.core.errors import ConfigError, MissingModalityError
from omni_vision.models.omni import build_model

RANGE = (-20.0, -12.0, -2.0, 20.0, 12.0, 4.0)
CFG: dict[str, Any] = {
    "name": "detect_3d",
    "num_classes": 3,
    "head": {"name": "deformable_detr_3d", "num_queries": 4, "num_layers": 2, "num_heads": 2},
    "matcher": {"name": "hungarian_3d"},
}


def _task(**kw: Any) -> Any:
    torch.manual_seed(0)
    where: dict[str, Any] = {"in_channels": 8, "bev_size": (6, 10), "pc_range": RANGE}
    return build("task", {**CFG, **kw}, task_name="boxes", **where)


def _box(x: float = 0.0, y: float = 0.0, speed: float = 0.0) -> list[float]:
    return [x, y, 1.0, 2.0, 4.0, 1.5, 0.3, speed, speed]


def _batch(*samples: list[tuple[int, list[float]]]) -> dict[str, Any]:
    return {
        "labels_3d": [torch.tensor([c for c, _ in s], dtype=torch.long) for s in samples],
        "boxes_3d": [torch.tensor([b for _, b in s]).view(-1, 9) for s in samples],
    }


def _out(logits: list[list[float]], boxes: list[list[float]]) -> dict[str, Tensor]:
    """The output of one layer for one sample."""
    return {
        "logits": torch.tensor(logits)[None, None],
        "boxes": encode_boxes(torch.tensor(boxes))[None, None],
    }


def _focal(logit: float, found: bool) -> float:
    p = 1 / (1 + math.exp(-logit))
    hit, miss = -0.25 * (1 - p) ** 2 * math.log(p), -0.75 * p**2 * math.log(1 - p)
    return hit if found else miss


def test_the_loss_has_the_known_value() -> None:
    task = _task()
    out = _out([[-1.0, 2.0, -3.0], [0.5, -2.0, -2.0]], [_box(1.0), _box(9.0)])
    out["boxes"][0, 0, 0, 7] += 0.5  # cos yaw
    parts = task.loss(out, task.targets(_batch([(1, _box(3.0, speed=2.0))]), {}))
    scores = [(-1.0, False), (2.0, True), (-3.0, False), (0.5, False), (-2.0, False), (-2.0, False)]
    cls = sum(_focal(*s) for s in scores)
    box = 2.0 + 0.5 + 0.2 * (2.0 + 2.0)
    assert float(parts["cls"]) == pytest.approx(cls, abs=1e-5)
    assert float(parts["box"]) == pytest.approx(box, abs=1e-5)
    assert float(parts["aux"]) == 0.0
    assert float(parts["loss"]) == pytest.approx(2.0 * cls + 0.25 * box, abs=1e-5)
    other = _task(class_weight=1.0, box_weight=3.0, velocity_weight=0.0)
    parts = other.loss(out, other.targets(_batch([(1, _box(3.0, speed=2.0))]), {}))
    assert float(parts["loss"]) == pytest.approx(cls + 3.0 * 2.5, abs=1e-5)


def test_the_loss_is_summed_over_the_layers_and_divided_by_the_boxes() -> None:
    task = _task()
    a = _out([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [_box(1.0), _box(5.0)])
    b = _out([[0.0, 0.5, 0.0], [0.0, 0.0, 2.0]], [_box(2.0), _box(7.0)])
    truth = [(0, _box(0.0)), (1, _box(6.0))]
    target = task.targets(_batch(truth), {})
    one, two = task.loss(a, target), task.loss(b, target)
    layers = {k: torch.cat([a[k], b[k]]) for k in a}
    both = task.loss(layers, target)
    torch.testing.assert_close(both["loss"], one["loss"] + two["loss"])
    torch.testing.assert_close(both["cls"], two["cls"])  # the last layer
    torch.testing.assert_close(both["box"], two["box"])
    torch.testing.assert_close(both["aux"], one["loss"])
    # The same sample twice, then together with one that has no boxes.
    twice = {k: v.repeat(1, 2, 1, 1) for k, v in a.items()}
    torch.testing.assert_close(task.loss(twice, task.targets(_batch(truth, truth), {})), one)
    mixed = task.loss(twice, task.targets(_batch(truth, []), {}))
    torch.testing.assert_close(mixed["box"], one["box"])
    assert mixed["cls"] > one["cls"]


def test_every_layer_is_matched_on_its_own() -> None:
    task = _task()
    near, far = [_box(1.0), _box(9.0)], [_box(9.0), _box(1.0)]
    a, b = (_out([[0.0] * 3] * 2, boxes) for boxes in (near, far))
    target = task.targets(_batch([(0, _box(0.0))]), {})
    both = task.loss({k: torch.cat([a[k], b[k]]) for k in a}, target)
    assert float(both["box"]) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("samples", [([], []), ([], [(2, _box(3.0))])])
def test_empty_sample_loss_is_finite(samples: Any) -> None:  # TC34
    task = _task()
    out = task.head(torch.rand(2, 8, 6, 10))
    parts = task.loss(out, task.targets(_batch(*samples), {}))
    parts["loss"].backward()
    assert all(v.isfinite() for v in parts.values())
    # DDP stops if a parameter has no gradient at all.
    assert not [n for n, p in task.named_parameters() if p.grad is None]
    assert all(p.grad.isfinite().all() for p in task.parameters())
    assert float(parts["cls"].detach()) > 0


def test_an_unknown_velocity_is_not_trained() -> None:
    task = _task()
    out = _out([[0.0, 0.0, 0.0]], [_box(2.0, speed=5.0)])
    out["boxes"].requires_grad_()
    parts = task.loss(out, task.targets(_batch([(0, _box(1.0, speed=math.nan))]), {}))
    assert float(parts["box"].detach()) == pytest.approx(1.0, abs=1e-6)  # the rest of the box is
    parts["loss"].backward()
    assert out["boxes"].grad is not None
    assert out["boxes"].grad.isfinite().all()
    assert not out["boxes"].grad[..., 8:].any()


def test_every_process_divides_by_the_average_number_of_boxes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = _task()
    out = _out([[0.0, 0.0, 0.0]], [_box(1.0)])
    target = task.targets(_batch([(0, _box(2.0))]), {})
    alone = task.loss(out, target)["loss"]
    dist = torch.distributed
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "all_reduce", lambda count: count.add_(4))  # the other one has 4
    torch.testing.assert_close(task.loss(out, target)["loss"], alone / 2.5)


def test_the_order_of_queries_and_boxes_does_not_matter() -> None:
    task = _task()
    logits = [[3.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 3.0]]
    boxes = [_box(1.0), _box(15.0), _box(-6.0, 2.0)]
    truth = [(0, _box(0.0)), (2, _box(-9.0, 6.0))]
    out, target = _out(logits, boxes), task.targets(_batch(truth), {})
    loss = task.loss(out, target)
    assert float(loss["box"]) == pytest.approx((1.0 + 3.0 + 4.0) / 2, abs=1e-5)
    for order in ([1, 2, 0], [2, 0, 1]):
        out = _out([logits[i] for i in order], [boxes[i] for i in order])
        for objects in (truth, truth[::-1]):
            target = task.targets(_batch(objects), {})
            torch.testing.assert_close(task.loss(out, target), loss)


def test_boxes_outside_the_bev_are_left_out() -> None:
    inside = (0, _box(19.0, -11.0))
    beyond = [(1, _box(*at)) for at in ((21.0, 0.0), (-21.0, 0.0), (0.0, 12.5), (0.0, -12.5))]
    target = _task().targets(_batch([*beyond[:2], inside, *beyond[2:]]), {})
    assert target["labels"][0].tolist() == [0]
    torch.testing.assert_close(target["boxes"][0], encode_boxes(torch.tensor([inside[1]])))


@pytest.mark.parametrize("label", [-1, 3])
def test_labels_must_be_known_classes(label: int) -> None:
    with pytest.raises(ValueError, match=r"tasks\.boxes\.num_classes is 3.*" + str(label)):
        _task().targets(_batch([(label, _box())]), {})


def test_the_data_must_have_boxes() -> None:
    with pytest.raises(ConfigError, match=r"tasks\.boxes needs 'boxes_3d'"):
        _task().targets({"image": torch.rand(1, 3, 64, 64)}, {})


def test_detections_are_the_best_pairs_of_query_and_class() -> None:
    task = _task(max_detections=3)
    first = _out([[9.0, 9.0, 9.0], [9.0, 9.0, 9.0]], [_box(7.0), _box(8.0)])
    last = _out([[2.0, -1.0, 0.5], [-4.0, 1.0, -5.0]], [_box(3.0, 4.0), _box(-6.0)])
    (found,) = task.detections({k: torch.cat([first[k], last[k]]) for k in last})
    assert found["labels"].tolist() == [0, 1, 2]
    torch.testing.assert_close(found["scores"], torch.tensor([2.0, 1.0, 0.5]).sigmoid())
    torch.testing.assert_close(found["boxes"][:, 0], torch.tensor([3.0, -6.0, 3.0]))
    torch.testing.assert_close(found["boxes"][0], torch.tensor(_box(3.0, 4.0)))
    assert len(_task(max_detections=300).detections(last)[0]["scores"]) == 6


def test_the_epoch_metric_scores_all_labeled_boxes() -> None:
    task = _task(metric={"name": "nuscenes_detection"})
    out = _out([[3.0, -9.0, -9.0]], [_box(1.0)])
    near, beyond = (0, _box(1.0)), (0, _box(30.0))  # outside the BEV, but it counts as missed
    task.update_epoch_metric(out, _batch([near]))
    assert float(task.epoch_metric.compute()["AP_car"]) == pytest.approx(1.0)
    task.epoch_metric.reset()
    task.update_epoch_metric(out, _batch([near, beyond]))
    assert float(task.epoch_metric.compute()["AP_car"]) < 0.6
    assert _task().epoch_metric is None


def test_the_weight_of_the_task_is_used() -> None:
    assert _task(weight=0.5).weight == 0.5


def _model_cfg(**kw: Any) -> dict[str, Any]:
    image = {"name": "timm_image", "model_name": "convnext_atto", "pretrained": False}
    neck = {"name": "fpn", "out_channels": 12}  # not that of the BEV
    return {"encoders": {"image": image}, "neck": neck, "fusion": {"name": "sum"}, **kw}


def test_the_model_gives_the_task_its_bev_map() -> None:
    bev = {"name": "ipm", "out_channels": 8, "bev_size": [6, 10], "pc_range": list(RANGE)}
    model = build_model(_model_cfg(bev_encoder=bev), {"boxes": CFG}, {})
    inputs = {"image": torch.rand(2, 1, 3, 3, 64, 96), "ego2img": torch.rand(2, 1, 3, 4, 4)}
    out = model(inputs)["boxes"]
    assert out["logits"].shape == (2, 2, 4, 3)
    assert out["boxes"].shape == (2, 2, 4, 10)
    with pytest.raises(MissingModalityError, match=r"boxes.*ego2img"):
        model({"image": inputs["image"]})


def test_the_task_needs_a_bev_encoder() -> None:
    with pytest.raises(ConfigError, match=r"tasks\.boxes: 'detect_3d' needs model\.bev_encoder"):
        build_model(_model_cfg(), {"boxes": CFG}, {})


@pytest.mark.parametrize(
    "bad",
    [
        {"num_classes": 0},
        {"head": None},
        {"box_weight": -1.0},
        {"class_weight": math.nan},
        {"velocity_weight": "high"},
        {"weight": math.inf},
    ],
)
def test_impossible_settings_are_named(bad: dict[str, Any]) -> None:
    with pytest.raises(ConfigError, match=rf"tasks\.boxes\.{next(iter(bad))}"):
        _task(**bad)


def test_the_export_gives_scores_and_decoded_boxes_of_the_last_layer() -> None:  # TC5
    task = _task()
    logits = torch.randn(2, 1, 4, 3)
    boxes = torch.stack([encode_boxes(torch.tensor([_box(float(i))] * 4))[None] for i in (1, 2)])
    out = task.export_outputs({"logits": logits, "boxes": boxes})
    assert list(out) == ["scores", "boxes"]
    torch.testing.assert_close(out["scores"], logits[1].sigmoid())
    torch.testing.assert_close(out["boxes"], torch.tensor([_box(2.0)] * 4)[None])
    assert task.export_angles == {"boxes": 6}
