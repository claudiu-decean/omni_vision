from typing import Any, ClassVar

import pytest
import torch
from torch import Tensor, nn

from omni_vision.core.errors import ConfigError, MissingModalityError
from omni_vision.core.geometry import focal_length
from omni_vision.core.registry import REGISTRY
from omni_vision.core.types import ViewGeometry
from omni_vision.models.bev.base import BevEncoder
from omni_vision.models.omni import OmniModel, build_model
from omni_vision.tasks.base import Task
from tests.doubles import MeanTask

TEACHER_DIMS = {"t1": 32, "t2": 24}


def _model_cfg(**extra_encoders: dict[str, Any]) -> dict[str, Any]:
    return {
        "encoders": {
            "image": {"name": "timm_image", "model_name": "convnext_atto", "pretrained": False},
            **extra_encoders,
        },
        "fusion": {"name": "sum"},
        "neck": {"name": "fpn_lite", "out_channels": 16},
        "loss_weighting": "fixed",
    }


def _tasks_cfg(**over: Any) -> dict[str, Any]:
    base = {"name": "distill_feature", "requires": ["image"], "hidden_dim": 8}
    return {
        "distill_t1": {**base, "teacher": "t1"},
        "distill_t2": {**base, "teacher": "t2", **over},
    }


def _model(**extra: dict[str, Any]) -> OmniModel:
    return build_model(_model_cfg(**extra), _tasks_cfg(), TEACHER_DIMS)


def test_omni_model_returns_output_per_task_with_shapes() -> None:  # TC8
    model = _model()
    out = model({"image": torch.rand(2, 3, 64, 96)})
    assert set(out) == {"distill_t1", "distill_t2"}
    assert out["distill_t1"]["summary"].shape == (2, 32)
    assert out["distill_t1"]["dense"].shape == (2, 32, 4, 6)
    assert out["distill_t2"]["dense"].shape == (2, 24, 4, 6)


def test_missing_modality_error_names_task_and_modality() -> None:  # TC10
    model = build_model(_model_cfg(), _tasks_cfg(requires=["image", "lidar"]), TEACHER_DIMS)
    with pytest.raises(MissingModalityError) as exc:
        model({"image": torch.rand(1, 3, 64, 64)})
    assert exc.value.task == "distill_t2"
    assert exc.value.modality == "lidar"
    assert "distill_t2" in str(exc.value)
    assert "lidar" in str(exc.value)


def test_dummy_lidar_encoder_fused_forward_succeeds() -> None:  # TC11
    model = _model(lidar={"name": "dummy_lidar", "in_channels": 5, "out_channels": 8})
    image = torch.rand(2, 3, 64, 96)
    lidar = torch.rand(2, 5, 32, 48)
    with_lidar = model({"image": image, "lidar": lidar})
    assert with_lidar["distill_t1"]["dense"].shape == (2, 32, 4, 6)
    # lidar features change the fused dense map
    model.eval()
    a = model.features({"image": image})
    b = model.features({"image": image, "lidar": lidar})
    assert not torch.allclose(a.dense, b.dense)


@pytest.mark.parametrize("hw", [(60, 96), (64, 100)])
def test_non_divisible_input_raises_stride_error(hw: tuple[int, int]) -> None:  # TC13
    model = _model()
    with pytest.raises(ValueError, match="divisible by 32"):
        model({"image": torch.rand(1, 3, *hw)})


def test_model_ignores_meta_and_teacher_keys() -> None:
    out = _model()(
        {"image": torch.rand(1, 3, 64, 64), "meta": [{}], "teacher/t1/summary": torch.rand(1, 32)}
    )
    assert set(out) == {"distill_t1", "distill_t2"}


def test_features_need_image() -> None:
    with pytest.raises(MissingModalityError, match="image"):
        _model().features({})


def test_build_model_rejects_encoder_key_mismatch() -> None:
    cfg = _model_cfg(depth={"name": "dummy_lidar"})
    with pytest.raises(ConfigError, match=r"model\.encoders\.depth"):
        build_model(cfg, _tasks_cfg(), TEACHER_DIMS)


def test_build_model_requires_image_encoder() -> None:
    cfg = _model_cfg()
    del cfg["encoders"]["image"]
    with pytest.raises(ConfigError, match="image"):
        build_model(cfg, _tasks_cfg(), TEACHER_DIMS)


def test_build_model_rejects_unknown_teacher_dim() -> None:
    with pytest.raises(ConfigError, match="t2"):
        build_model(_model_cfg(), _tasks_cfg(), {"t1": 32})


def test_build_model_from_composed_config() -> None:
    from omni_vision.config import compose

    cfg = compose(
        [
            "model.encoders.image.model_name=convnext_atto",
            "model.encoders.image.pretrained=false",
            "model.neck.out_channels=16",
        ]
    )
    model = build_model(cfg.model, cfg.tasks, {"dinov3": 768, "siglip2": 768})
    assert set(model.tasks) == {"distill_dinov3", "distill_siglip2"}


class PlainEncoder(nn.Module):
    """Meets the image encoder contract without inheriting from it."""

    modality = "image"
    channels: ClassVar[list[int]] = [4, 8, 8, 12]
    strides: ClassVar[list[int]] = [4, 8, 16, 32]

    def __init__(self) -> None:
        super().__init__()
        self.convs = nn.ModuleList(
            nn.Conv2d(3, c, s, stride=s) for c, s in zip(self.channels, self.strides, strict=True)
        )

    def forward(self, x: Tensor) -> list[Tensor]:
        return [conv(x) for conv in self.convs]


def _use_encoder(monkeypatch: pytest.MonkeyPatch, cls: type[nn.Module]) -> dict[str, Any]:
    monkeypatch.setitem(REGISTRY._items["modality"], "custom", cls)
    return {**_model_cfg(), "encoders": {"image": {"name": "custom"}}}


def test_non_timm_encoder_builds_and_runs(monkeypatch: pytest.MonkeyPatch) -> None:  # TC17
    model = build_model(_use_encoder(monkeypatch, PlainEncoder), _tasks_cfg(), TEACHER_DIMS)
    out = model({"image": torch.rand(2, 3, 64, 96)})
    assert out["distill_t1"]["dense"].shape == (2, 32, 4, 6)


def test_resnet18_backbone_builds_and_runs() -> None:  # TC17
    cfg = _model_cfg()
    cfg["encoders"]["image"]["model_name"] = "resnet18"
    out = build_model(cfg, _tasks_cfg(), TEACHER_DIMS)({"image": torch.rand(2, 3, 64, 96)})
    assert out["distill_t1"]["dense"].shape == (2, 32, 4, 6)


@pytest.mark.parametrize(
    ("attribute", "value"),
    [("channels", None), ("strides", None), ("strides", [2, 4, 8, 16]), ("channels", [4, 8])],
)
def test_contract_violation_names_config_path_and_attribute(  # TC16
    monkeypatch: pytest.MonkeyPatch, attribute: str, value: Any
) -> None:
    broken = type("Broken", (PlainEncoder,), {})
    monkeypatch.setattr(PlainEncoder, "__init__", nn.Module.__init__)
    if value is None:
        monkeypatch.delattr(PlainEncoder, attribute)
    else:
        setattr(broken, attribute, value)
    with pytest.raises(ConfigError, match=rf"model\.encoders\.image.*custom.*{attribute}"):
        build_model(_use_encoder(monkeypatch, broken), _tasks_cfg(), TEACHER_DIMS)


def test_neck_contract_violation_names_config_path(monkeypatch: pytest.MonkeyPatch) -> None:  # TC16
    class NoSummary(nn.Module):
        out_channels = 8

        def __init__(self, in_channels: list[int]) -> None:
            super().__init__()

    monkeypatch.setitem(REGISTRY._items["neck"], "custom", NoSummary)
    with pytest.raises(ConfigError, match=r"model\.neck.*custom.*summary_channels"):
        build_model({**_model_cfg(), "neck": {"name": "custom"}}, _tasks_cfg(), TEACHER_DIMS)


def test_misplaced_encoder_error_says_where_it_belongs() -> None:
    cfg = {**_model_cfg(), "encoders": {"image": {"name": "dummy_lidar"}}}
    with pytest.raises(ConfigError, match=r"put it under model\.encoders\.lidar"):
        build_model(cfg, _tasks_cfg(), TEACHER_DIMS)


def test_non_image_encoder_contract_is_checked(monkeypatch: pytest.MonkeyPatch) -> None:  # TC16
    class NoChannels(nn.Module):
        modality = "lidar"

    monkeypatch.setitem(REGISTRY._items["modality"], "custom", NoChannels)
    with pytest.raises(ConfigError, match=r"model\.encoders\.lidar.*custom.*out_channels"):
        _model(lidar={"name": "custom"})


class BareTask(nn.Module):
    def __init__(self, **_: Any) -> None:
        super().__init__()


class NoTargetTask(Task):
    def __init__(self, task_name: str, **_: Any) -> None:
        super().__init__(task_name, ("image",))


class NoLossTask(NoTargetTask):
    def targets(self, batch: Any, teachers: Any) -> Any:
        return None

    def forward(self, f: Any) -> Any:
        return None


class DuckTask(nn.Module):
    """Not a ``Task``, and its loss is a submodule."""

    requires, weight, teacher = ("image",), 1.0, None

    def __init__(self, **_: Any) -> None:
        super().__init__()
        self.loss = nn.MSELoss()

    def forward(self, f: Any) -> Any:
        return {"mean": f.summary.mean(dim=1)}

    def targets(self, batch: Any, teachers: Any) -> Any:
        return None

    def metrics(self, out: Any, target: Any) -> dict[str, Tensor]:
        return {}


class NoForwardTask(DuckTask):
    forward = nn.Module.forward


@pytest.mark.parametrize(
    ("cls", "attribute"),
    [
        (BareTask, "requires"),
        (NoTargetTask, "forward"),
        (NoLossTask, "loss"),
        (NoForwardTask, "forward"),
    ],
)
def test_task_contract_violation_names_config_path(  # TC16
    monkeypatch: pytest.MonkeyPatch, cls: type[nn.Module], attribute: str
) -> None:
    monkeypatch.setitem(REGISTRY._items["task"], "custom", cls)
    with pytest.raises(ConfigError, match=rf"tasks\.boxes.*custom.*{attribute}"):
        build_model(_model_cfg(), {"boxes": {"name": "custom"}}, {})


def test_task_needs_only_the_contract_not_the_base_class(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(REGISTRY._items["task"], "custom", DuckTask)
    model = build_model(_model_cfg(), {"boxes": {"name": "custom"}}, {})
    assert set(model({"image": torch.rand(1, 3, 64, 64)})) == {"boxes"}


def test_task_requires_must_be_a_list() -> None:
    with pytest.raises(ConfigError, match=r"tasks\.distill_t2\.requires must be a list"):
        build_model(_model_cfg(), _tasks_cfg(requires="image"), TEACHER_DIMS)


def test_task_without_teacher_must_define_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MeanTask, "targets", Task.targets)
    monkeypatch.setitem(REGISTRY._items["task"], "custom", MeanTask)
    with pytest.raises(ConfigError, match=r"tasks\.boxes.*custom.*targets"):
        build_model(_model_cfg(), {"boxes": {"name": "custom"}}, {})


def test_forward_runs_and_checks_only_the_named_tasks() -> None:
    model = build_model(_model_cfg(), _tasks_cfg(requires=["image", "lidar"]), TEACHER_DIMS)
    image = {"image": torch.rand(1, 3, 64, 64)}
    assert set(model(image, tasks=["distill_t1"])) == {"distill_t1"}
    with pytest.raises(MissingModalityError, match="distill_t2"):
        model(image, tasks=["distill_t2"])


def test_missing_modality_error_does_not_list_labels_as_modalities() -> None:
    model = build_model(_model_cfg(), _tasks_cfg(requires=["image", "lidar"]), TEACHER_DIMS)
    with pytest.raises(MissingModalityError) as exc:
        model({"image": torch.rand(1, 3, 64, 64), "boxes_3d": [], "labels_3d": []})
    assert exc.value.present == ["image"]


class SeenBev(BevEncoder):
    """Keeps what it was called with; its map is the mean image feature of each sample."""

    def __init__(self, in_channels: int, level_strides: tuple[int, ...]) -> None:
        super().__init__(out_channels=in_channels, bev_size=(4, 6), pc_range=PC_RANGE)
        self.level_strides = level_strides

    def forward(self, levels: list[Tensor], views: ViewGeometry) -> Tensor:
        self.seen = levels, views
        b, n = views.ego2img.shape[:2]
        mean = levels[0].mean(dim=(2, 3)).view(b, n, -1).mean(1)
        return mean[:, :, None, None].expand(-1, -1, *self.bev_size)


PC_RANGE = (-8.0, -8.0, -3.0, 8.0, 8.0, 5.0)


def _bev_cfg(monkeypatch: pytest.MonkeyPatch, cls: type[nn.Module] = SeenBev) -> dict[str, Any]:
    monkeypatch.setitem(REGISTRY._items["bev_encoder"], "custom", cls)
    neck = {"name": "fpn", "out_channels": 8}
    return {**_model_cfg(), "neck": neck, "bev_encoder": {"name": "custom"}}


def _multiview(b: int = 2, t: int = 2, n: int = 3) -> dict[str, Tensor]:
    return {"image": torch.rand(b, t, n, 3, 64, 96), "ego2img": torch.rand(b, t, n, 4, 4)}


def test_multiview_images_reach_the_bev_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    model = build_model(_bev_cfg(monkeypatch), {}, {}).eval()
    batch = _multiview()
    f = model.features(batch)
    assert f.bev is not None
    assert f.bev.shape == (2, 8, 4, 6)
    bev: Any = model.bev_encoder
    levels, views = bev.seen
    assert bev.level_strides == (8, 16, 32, 64)
    assert [tuple(m.shape) for m in levels] == [
        (6, 8, 8, 12), (6, 8, 4, 6), (6, 8, 2, 3), (6, 8, 1, 2),
    ]  # fmt: skip
    assert views.image_size == (64, 96)
    assert torch.equal(views.ego2img, batch["ego2img"][:, -1])  # the current frame
    assert torch.equal(views.focal, focal_length(views.ego2img))
    # Camera 1 of sample 1 is at 1 * 3 + 1 in the flat batch.
    alone = model.neck(model.encoders["image"](batch["image"][1, -1, 1][None])).levels[0]
    torch.testing.assert_close(levels[0][4], alone[0], atol=1e-5, rtol=1e-4)


def test_image_shape_must_fit_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    single = {"image": torch.rand(2, 3, 64, 96)}
    detector = build_model(_bev_cfg(monkeypatch), {}, {})
    with pytest.raises(ValueError, match=r"bev_encoder.*\[B,T,N,3,H,W\].*\[2, 3, 64, 96\]"):
        detector.features(single)
    with pytest.raises(ValueError, match=r"no bev_encoder.*\[B,3,H,W\].*\[2, 2, 3, 3, 64, 96\]"):
        _model().features(_multiview())
    with pytest.raises(MissingModalityError, match="ego2img"):
        detector.features({"image": _multiview()["image"]})


@pytest.mark.parametrize("shape", [(2, 3, 4, 4), (2, 1, 3, 4, 4), (2, 2, 5, 4, 4), (2, 2, 3, 3, 4)])
def test_ego2img_must_match_the_images(
    monkeypatch: pytest.MonkeyPatch, shape: tuple[int, ...]
) -> None:
    model = build_model(_bev_cfg(monkeypatch), {}, {})
    with pytest.raises(ValueError, match=r"ego2img.*\[2, 2, 3, 4, 4\]"):
        model.features({**_multiview(), "ego2img": torch.rand(shape)})


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("bev_size", 4), ("bev_size", [4]), ("bev_size", [4.7, 6]),
        ("pc_range", [0, 0, 0, 1, 1]), ("pc_range", [0, 0, 0, 1, 1, float("inf")]),
    ],
)  # fmt: skip
def test_bev_encoder_base_names_a_bad_setting(setting: str, value: Any) -> None:
    good: dict[str, Any] = {"out_channels": 8, "bev_size": [4, 6], "pc_range": list(PC_RANGE)}
    with pytest.raises(ConfigError, match=rf"model\.bev_encoder: .*'{setting}'"):
        BevEncoder(**{**good, setting: value})
    assert BevEncoder(**good).bev_size == (4, 6)


def test_whole_numbers_in_the_bev_range_become_floats() -> None:
    encoder = BevEncoder(out_channels=8, bev_size=[4, 6], pc_range=[-50, -50, -3, 50, 50, 5])
    assert torch.tensor(encoder.pc_range).dtype == torch.float32


def test_bev_encoder_contract_is_checked(monkeypatch: pytest.MonkeyPatch) -> None:  # TC16
    class NoSize(nn.Module):
        out_channels, pc_range = 8, PC_RANGE

        def __init__(self, **_: Any) -> None:
            super().__init__()

    with pytest.raises(ConfigError, match=r"model\.bev_encoder: .*'bev_size' is missing"):
        build_model(_bev_cfg(monkeypatch, NoSize), {}, {})

    class OneNumber(NoSize):
        bev_size = (4,)

    with pytest.raises(ConfigError, match=r"model\.bev_encoder: .*'bev_size'"):
        build_model(_bev_cfg(monkeypatch, OneNumber), {}, {})

    class Inverted(NoSize):
        bev_size, pc_range = (4, 6), (8.0, -8.0, -3.0, -8.0, 8.0, 5.0)

    with pytest.raises(ConfigError, match=r"model\.bev_encoder: .*'pc_range'"):
        build_model(_bev_cfg(monkeypatch, Inverted), {}, {})


def test_a_bev_encoder_needs_a_neck_with_levels(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = {**_bev_cfg(monkeypatch), "neck": {"name": "fpn_lite", "out_channels": 8}}
    with pytest.raises(ConfigError, match=r"model\.neck: .*'fpn_lite'.*'level_strides' is missing"):
        build_model(cfg, {}, {})
    cfg = _bev_cfg(monkeypatch)
    cfg["encoders"]["lidar"] = {"name": "dummy_lidar", "in_channels": 5, "out_channels": 8}
    with pytest.raises(ConfigError, match=r"model\.bev_encoder.*lidar"):
        build_model(cfg, {}, {})
