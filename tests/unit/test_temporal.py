"""Earlier BEV maps are aligned to the current pose and fused, without gradients."""

import math
from typing import Any

import pytest
import torch
from torch import Tensor

from omni_vision.components import build
from omni_vision.core.errors import ConfigError, MissingModalityError
from omni_vision.core.geometry import invert_rigid, rigid_transform
from omni_vision.core.registry import REGISTRY
from omni_vision.data.datamodule import collate
from omni_vision.models.bev.sampling import cell_centers
from omni_vision.models.bev.temporal import WarpConcatFusion, warp_bev
from omni_vision.models.omni import OmniModel, build_model

RANGE = (-20.0, -12.0, -2.0, 20.0, 12.0, 4.0)
SHAPE = (24, 40)  # cells of 1 m


def _motion(x: float = 0.0, y: float = 0.0, yaw: float = 0.0) -> Tensor:
    """Current ego -> earlier ego, if the car has since moved by ``x, y`` and turned by ``yaw``."""
    now_in_then = rigid_transform([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)], [x, y, 0])
    return now_in_then.float()[None]


def _object(x: float, y: float) -> Tensor:
    """A map with a smooth blob at ``(x, y)``."""
    cells = cell_centers(SHAPE, RANGE, 1)[:, :, 0, :2]
    return (-(cells - torch.tensor([x, y])).square().sum(-1) / 8).exp()[None, None]


@pytest.mark.parametrize("motion", [(3.0, 0.0, 0.0), (0.0, -2.0, 0.0), (2.0, 1.0, 0.3)])
def test_warp_aligns_static_object_under_ego_motion(motion: tuple[float, ...]) -> None:  # TC35
    now_in_then = _motion(*motion)
    then = torch.tensor([6.0, 2.0, 0.0, 1.0])
    now = invert_rigid(now_in_then[0]) @ then
    warped, covered = warp_bev(_object(6.0, 2.0), now_in_then, RANGE)
    expected = _object(float(now[0]), float(now[1]))
    assert (warped - expected)[covered].abs().max() < 0.07  # interpolation between cells
    assert (_object(6.0, 2.0) - expected)[covered].abs().max() > 0.3


def test_cells_outside_the_earlier_map_are_not_covered() -> None:
    _, covered = warp_bev(_object(0.0, 0.0), _motion(x=3.0), RANGE)
    assert covered[0, 0, :, :37].all()  # the car drove 3 m ahead, so the last 3 m are new
    assert not covered[0, 0, :, 37:].any()
    flat = torch.ones(1, 1, *SHAPE)
    warped, covered = warp_bev(flat, _motion(x=2.6, y=0.7, yaw=0.2), RANGE)
    torch.testing.assert_close(warped[covered], torch.ones(int(covered.sum())))


def _fusion(history: int = 1, **kw: Any) -> Any:
    torch.manual_seed(0)
    cfg = {"name": "warp_concat", "history": list(range(-history, 0)), **kw}
    return build("temporal", cfg, in_channels=4, pc_range=RANGE)


def test_the_current_map_replaces_what_is_missing() -> None:
    fusion = _fusion()
    bev, other, third = torch.rand(3, 1, 4, *SHAPE)
    yes, no = torch.tensor([[True]]), torch.tensor([[False]])
    still, far = _motion()[None], _motion(x=100.0)[None]
    same = fusion(bev, bev[:, None], still, yes)
    for history in (other, third):
        torch.testing.assert_close(fusion(bev, history[:, None], still, no), same)
        torch.testing.assert_close(fusion(bev, history[:, None], far, yes), same)
    assert not torch.allclose(fusion(bev, other[:, None], still, yes), same)


def test_every_earlier_frame_has_its_own_place() -> None:
    fusion = _fusion(history=2)
    bev, old, recent = torch.rand(3, 2, 4, *SHAPE)
    motion = torch.stack([_motion(x=2.0)[0], _motion(x=1.0)[0]]).expand(2, -1, -1, -1).clone()
    valid = torch.tensor([[False, True], [True, True]])
    out = fusion(bev, torch.stack([old, recent], 1), motion, valid)
    swapped = fusion(bev, torch.stack([recent, old], 1), motion, valid)
    assert not torch.allclose(out, swapped)
    alone = fusion(bev[1:], torch.stack([old, recent], 1)[1:], motion[1:], valid[1:])
    torch.testing.assert_close(out[1:], alone)
    # The frame that the first sample does not have makes no difference.
    other = fusion(bev, torch.stack([old + 1, recent], 1), motion, valid)
    torch.testing.assert_close(out[0], other[0])
    assert not torch.allclose(out[1], other[1])


def _model(history: list[int] | None = None, **temporal: Any) -> OmniModel:
    torch.manual_seed(0)
    bev = {"name": "ipm", "out_channels": 8, "bev_size": [6, 10], "pc_range": list(RANGE)}
    cfg = {
        "encoders": {
            "image": {"name": "timm_image", "model_name": "convnext_atto", "pretrained": False}
        },
        "neck": {"name": "fpn", "out_channels": 12, "summary_norm": False},
        "fusion": {"name": "sum"},
        "bev_encoder": bev,
        "temporal": {"name": "warp_concat", "history": history or [], **temporal},
    }
    head = {"name": "deformable_detr_3d", "num_queries": 4, "num_layers": 1, "num_heads": 2}
    task = {
        "name": "detect_3d",
        "num_classes": 3,
        "head": head,
        "matcher": {"name": "hungarian_3d"},
    }
    return build_model(cfg, {"boxes": task}, {})


def _batch(history: list[int]) -> dict[str, Any]:
    data: Any = build("dataset", {"name": "synthetic_multiview", "history": history})
    return dict(collate([data[1], data[2]]))  # neither starts a scene


@pytest.mark.parametrize("half", [False, True])
def test_history_has_no_gradient_and_single_frame_works(half: bool) -> None:  # TC36
    model, batch = _model([-1]), _batch([-1])
    batch["image"].requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=half):
        bev = model.features(batch).bev
    assert bev is not None
    loss: Any = bev.float().square().sum()
    loss.backward()
    grad = batch["image"].grad
    assert grad is not None
    assert not grad[:, 0].any()
    assert grad[:, 1].any()
    parts = (model.encoders, model.neck, model.bev_encoder, model.temporal)
    for part in parts:
        assert isinstance(part, torch.nn.Module)
        assert not [n for n, p in part.named_parameters() if p.grad is None]

    single = _model()
    assert single.temporal is None
    out = single(_batch([]))["boxes"]
    assert out["logits"].shape == (1, 2, 4, 3)
    # Without fusion, earlier frames in the data change nothing.
    torch.testing.assert_close(single.eval()(_batch([-1])), single(_batch([])))


def test_the_earlier_frame_changes_the_result() -> None:
    model, batch = _model([-1]).eval(), _batch([-1])
    out = model(batch)["boxes"]["logits"]
    changed = {**batch, "image": batch["image"].clone()}
    changed["image"][:, 0] = 1 - changed["image"][:, 0]
    assert not torch.allclose(model(changed)["boxes"]["logits"], out)
    missing = {**batch, "history_valid": torch.zeros(2, 1, dtype=torch.bool)}
    changed["history_valid"] = missing["history_valid"]
    torch.testing.assert_close(model(missing), model(changed))


def test_each_earlier_frame_uses_its_own_cameras() -> None:
    model, batch = _model([-2, -1]).eval(), _batch([-2, -1])
    seen = []
    assert model.bev_encoder is not None
    model.bev_encoder.register_forward_hook(lambda _, args, out: seen.append(args[1].ego2img))
    batch["ego2img"] = batch["ego2img"] * torch.tensor([3.0, 2.0, 1.0]).view(1, 3, 1, 1, 1)
    model(batch)
    assert [len(s) for s in seen] == [2, 4]
    torch.testing.assert_close(seen[0], batch["ego2img"][:, 2])
    torch.testing.assert_close(seen[1], batch["ego2img"][:, :2].flatten(0, 1))


def test_samples_keep_their_own_history() -> None:
    model, batch = _model([-2, -1]).eval(), _batch([-2, -1])
    batch["history_valid"][:] = True
    both = model.features(batch).bev
    second = {k: v[1:] for k, v in batch.items()}
    alone = model.features(second).bev
    assert both is not None
    assert alone is not None
    torch.testing.assert_close(both[1:], alone, atol=1e-4, rtol=1e-4)


def test_earlier_frames_run_without_dropout_and_leave_the_modes_alone() -> None:
    model, batch = _model([-1]).train(), _batch([-1])
    model.freeze(["neck"])
    before = {name: m.training for name, m in model.named_modules()}
    assert model.bev_encoder is not None
    assert model.temporal is not None
    seen = []
    parts = (model.encoders["image"], model.bev_encoder, model.temporal)
    for part in parts:
        part.register_forward_hook(
            lambda m, *_: seen.append((type(m).__name__, {c.training for c in m.modules()}))
        )
    model(batch)
    image, bev, fusion = (type(p).__name__ for p in parts)
    now, earlier = {True}, {False}
    expected = [(image, now), (bev, now), (image, earlier), (bev, earlier), (fusion, now)]
    assert seen == expected
    assert {name: m.training for name, m in model.named_modules()} == before


def test_the_tasks_get_the_channels_of_the_fusion(monkeypatch: pytest.MonkeyPatch) -> None:
    class Wider(WarpConcatFusion):
        def __init__(self, in_channels: int, **kw: Any) -> None:
            super().__init__(in_channels, **kw)
            self.out_channels = 2 * in_channels

        def forward(self, *args: Tensor) -> Tensor:
            return super().forward(*args).repeat(1, 2, 1, 1)

    monkeypatch.setitem(REGISTRY._items["temporal"], "warp_concat", Wider)
    assert _model([-1])(_batch([-1]))["boxes"]["logits"].shape == (1, 2, 4, 3)


def test_data_that_does_not_fit_is_named() -> None:
    model = _model([-1])
    with pytest.raises(ValueError, match=r"built for 1 earlier frames.*have 0.*data\.history"):
        model(_batch([]))
    batch = _batch([-1])
    del batch["ego_motion"]
    with pytest.raises(MissingModalityError, match="ego_motion"):
        model(batch)
    with pytest.raises(ConfigError, match=r"model\.temporal\.num_blocks"):
        _model([-1], num_blocks=0)


def test_the_fusion_needs_a_bev_encoder() -> None:
    cfg = {
        "encoders": {
            "image": {"name": "timm_image", "model_name": "convnext_atto", "pretrained": False}
        },
        "neck": {"name": "fpn_lite"},
        "fusion": {"name": "sum"},
        "temporal": {"name": "warp_concat", "history": [-1]},
    }
    with pytest.raises(ConfigError, match=r"model\.temporal.*needs model\.bev_encoder"):
        build_model(cfg, {}, {})
