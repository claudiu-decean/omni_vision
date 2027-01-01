import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf

from omni_vision.components import build
from omni_vision.config import compose
from omni_vision.core.boxes import DETECTION_CLASSES
from omni_vision.core.errors import ConfigError, DatasetNotFoundError
from omni_vision.core.geometry import project
from omni_vision.data.datamodule import OmniDataModule
from omni_vision.data.nuscenes_multiview import _velocity, check_history

pytestmark = pytest.mark.integration


def _ds(root: Path, split: str = "train", **kw: Any) -> Any:
    cfg = {"name": "nuscenes_multiview", "root": str(root), "image_size": [36, 64]}
    return build(
        "dataset", {**cfg, "val_split": "last", "val_scenes": 1, **kw}, split=split, seed=0
    )


def _edit(root: Path, table: str, change: Any) -> None:
    path = root / "v1.0-mini" / f"{table}.json"
    rows = json.loads(path.read_text())
    for row in rows:
        change(row)
    path.write_text(json.dumps(rows))


def test_multiview_sample_keys_and_shapes(fake_nuscenes: Path) -> None:  # TC19
    ds = _ds(fake_nuscenes)
    assert len(ds) == 4  # two scenes with two keyframes
    sample = ds[1]
    shapes = {k: tuple(v.shape) for k, v in sample.items() if isinstance(v, torch.Tensor)}
    assert shapes == {
        "image": (2, 6, 3, 36, 64),
        "ego2img": (2, 6, 4, 4),
        "ego_motion": (1, 4, 4),
        "history_valid": (1,),
        "boxes_3d": (1, 9),
        "labels_3d": (1,),
    }
    assert {sample[k].dtype for k in ("image", "ego2img", "ego_motion", "boxes_3d")} == {
        torch.float32
    }
    assert [f.sample_token for f in ds.frames] == ["s0k0", "s0k1", "s1k0", "s1k1"]
    assert sample["meta"] == ds.meta(1)
    assert torch.tensor(sample["meta"]["global_from_ego"])[:3, 3].tolist() == [605.0, 1600.0, 0.0]


def test_boxes_ten_classes_ego_frame_and_velocity(fake_nuscenes: Path) -> None:  # TC23
    first, second = _ds(fake_nuscenes)[0], _ds(fake_nuscenes)[1]
    # The cone has no lidar or radar points, and the animal is not a detection class.
    assert [DETECTION_CLASSES[i] for i in first["labels_3d"]] == ["car"]
    velocity = [10.0, 2.0]  # 5 m and 1 m in 0.5 s
    expected = torch.tensor([[20.0, 0.0, 1.0, 2.0, 4.0, 1.5, math.pi / 4, *velocity]])
    torch.testing.assert_close(first["boxes_3d"], expected, atol=1e-4, rtol=0)
    expected[0, 1] = 1.0
    torch.testing.assert_close(second["boxes_3d"], expected, atol=1e-4, rtol=0)


def test_the_number_of_classes_is_known(fake_nuscenes: Path) -> None:
    assert _ds(fake_nuscenes).num_classes == len(DETECTION_CLASSES)


def test_boxes_turn_with_the_car(fake_nuscenes: Path) -> None:
    quarter = [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]  # the car faces global y
    _edit(fake_nuscenes, "ego_pose", lambda p: p.update(rotation=quarter))
    box = _ds(fake_nuscenes)[0]["boxes_3d"]
    expected = [0.0, -20.0, 1.0, 2.0, 4.0, 1.5, -math.pi / 4, 2.0, -10.0]
    torch.testing.assert_close(box, torch.tensor([expected]), atol=1e-4, rtol=0)


def test_velocity_is_unknown_without_a_close_neighbour(fake_nuscenes: Path) -> None:
    assert _ds(fake_nuscenes, "val")[0]["boxes_3d"][0, 7:].isnan().all()  # track of one box
    _edit(
        fake_nuscenes,
        "sample",
        lambda s: s.update(timestamp=s["timestamp"] * (4 if s["token"].endswith("k1") else 1)),
    )
    assert _ds(fake_nuscenes)[0]["boxes_3d"][0, 7:].isnan().all()  # 2 s apart


def _track(*steps: tuple[float, float]) -> tuple[dict[str, Any], dict[str, float]]:
    """Annotations of one object at (seconds, global x), linked in order."""
    rows = {
        str(i): {
            "sample_token": f"s{i}",
            "translation": [x, 0.0, 0.0],
            "prev": str(i - 1) if i else "",
            "next": str(i + 1) if i + 1 < len(steps) else "",
        }
        for i, (_, x) in enumerate(steps)
    }
    return rows, {f"s{i}": t for i, (t, _) in enumerate(steps)}


@pytest.mark.parametrize(
    ("steps", "at", "expected"),
    [
        (((0, 0), (0.5, 1), (1, 6)), 1, 6.0),  # centered, not 2 or 10
        (((0, 0), (0.5, 1), (1, 6)), 0, 2.0),
        (((0, 0), (0.5, 1), (1, 6)), 2, 10.0),
        (((0, 0), (1, 1), (2, 6)), 1, 3.0),  # 2 s between both neighbours is still allowed
        (((0, 0), (2, 6)), 0, math.nan),  # 2 s to a single neighbour is not
        (((0, 0), (1.6, 1), (3.2, 6)), 1, math.nan),
        (((0, 0),), 0, math.nan),
    ],
)
def test_velocity_follows_the_devkit_rules(
    steps: tuple[tuple[float, float], ...], at: int, expected: float
) -> None:
    rows, seconds = _track(*steps)
    velocity = _velocity(rows[str(at)], rows, seconds)
    torch.testing.assert_close(velocity[0].item(), expected, equal_nan=True)


def test_box_with_radar_points_only_is_kept(fake_nuscenes: Path) -> None:
    _edit(
        fake_nuscenes,
        "sample_annotation",
        lambda a: a.update(num_radar_pts=int("cone" in a["token"])),
    )
    labels = _ds(fake_nuscenes)[0]["labels_3d"]
    assert [DETECTION_CLASSES[i] for i in labels] == ["car", "traffic_cone"]


def test_ego2img_uses_the_camera_time_pose_and_the_resized_image(fake_nuscenes: Path) -> None:
    sample = _ds(fake_nuscenes)[1]
    # The car is 20 m ahead of the lidar pose, 1 m to the left and 1 m high. The camera is 1 m
    # ahead of the axle and fires 1 m later: 18 m, 1 m left, 0.5 m below the camera.
    pixels, depth = project(sample["boxes_3d"][:, :3], sample["ego2img"][-1])
    torch.testing.assert_close(depth[0], torch.tensor([18.0]), atol=1e-3, rtol=0)
    full = torch.tensor([15.5 - 20 / 18, 8.5 + 20 * 0.5 / 18])
    torch.testing.assert_close(pixels[0, 0], full * 2 + 0.5, atol=1e-2, rtol=0)  # 32x18 to 64x36
    assert (depth[1:, 0] < 0).sum() == 3  # the three cameras that look backwards


def test_ego_motion_maps_the_current_frame_to_history(fake_nuscenes: Path) -> None:
    sample = _ds(fake_nuscenes)[1]
    motion = sample["ego_motion"][0] @ torch.tensor([0.0, 0.0, 0.0, 1.0])
    assert motion[:3].tolist() == [5.0, 0.0, 0.0]  # the car drove 5 m since then
    assert sample["history_valid"].tolist() == [True]
    before = _ds(fake_nuscenes)[0]
    torch.testing.assert_close(sample["image"][0], before["image"][-1])
    torch.testing.assert_close(sample["ego2img"][0], before["ego2img"][-1])
    for key in ("image", "ego2img"):  # so the checks above can tell the frames apart
        assert not torch.allclose(sample[key][0], sample[key][-1], atol=1e-2)


def test_scene_start_history_is_invalid_not_other_scene(fake_nuscenes: Path) -> None:  # TC24
    ds = _ds(fake_nuscenes, history=[-1, -2])
    start = ds[2]  # the first keyframe of the second scene
    assert [f.scene_token for f in ds.frames] == ["scene0", "scene0", "scene1", "scene1"]
    assert start["history_valid"].tolist() == [False, False]
    torch.testing.assert_close(start["ego_motion"], torch.eye(4).expand(2, 4, 4))
    for t in range(2):
        torch.testing.assert_close(start["ego2img"][t], start["ego2img"][-1])
        torch.testing.assert_close(start["image"][t], start["image"][-1])
    assert ds[3]["history_valid"].tolist() == [False, True]  # oldest first


@pytest.mark.parametrize("history", [[0], [1], [-1, -1], [-1.5], -2, None, "-1"])
def test_history_must_list_earlier_frames(fake_nuscenes: Path, history: Any) -> None:
    with pytest.raises(ConfigError, match=r"data\.history"):
        _ds(fake_nuscenes, history=history)


def test_history_accepts_a_hydra_list() -> None:
    assert check_history(OmegaConf.create([-1, -4])) == [-4, -1]


def test_no_history_and_fewer_cameras(fake_nuscenes: Path) -> None:
    sample = _ds(fake_nuscenes, history=[], cameras=["CAM_BACK", "CAM_FRONT"])[1]
    assert sample["image"].shape == (1, 2, 3, 36, 64)
    assert sample["ego_motion"].shape == (0, 4, 4)
    six = _ds(fake_nuscenes)[1]["ego2img"][-1]  # CAMERAS order: front first, back fourth
    torch.testing.assert_close(sample["ego2img"][0], six[[3, 0]])


def test_missing_annotation_table_shows_layout(fake_nuscenes: Path) -> None:  # TC25
    (fake_nuscenes / "v1.0-mini" / "sample_annotation.json").unlink()
    with pytest.raises(DatasetNotFoundError, match=r"(?s)sample_annotation.json is missing.*Expec"):
        _ds(fake_nuscenes)


def test_missing_images_show_layout(fake_nuscenes: Path) -> None:
    (fake_nuscenes / "samples").rename(fake_nuscenes / "elsewhere")
    with pytest.raises(DatasetNotFoundError, match=r"(?s)s0k0\.jpg is missing.*samples/CAM_FRONT/"):
        _ds(fake_nuscenes)


def test_sample_without_a_camera_is_rejected(fake_nuscenes: Path) -> None:
    _edit(
        fake_nuscenes,
        "sample_data",
        lambda d: d.update(is_key_frame=d["is_key_frame"] and "CAM_BACK/s0k0" not in d["filename"]),
    )
    with pytest.raises(ConfigError, match=r"s0k0 has no keyframe of \['CAM_BACK'\]"):
        _ds(fake_nuscenes)


def test_augmentation_changes_colors_but_not_geometry(fake_nuscenes: Path) -> None:
    plain, augmented = _ds(fake_nuscenes)[1], _ds(fake_nuscenes, augment=True)[1]
    assert not torch.equal(plain["image"], augmented["image"])
    torch.testing.assert_close(plain["ego2img"], augmented["ego2img"])
    for sample in (plain, augmented):  # the white patch, at 2-10 of 32 and 5-13 of 18 pixels
        image = sample["image"].mean(2)
        inside, outside = image[..., 12:24, 6:18], image[..., 22:]
        assert (inside.amin((-1, -2)) > outside.amax((-1, -2))).all()
    val = [_ds(fake_nuscenes, "val", augment=a)[0]["image"] for a in (True, False)]
    torch.testing.assert_close(*val)


def test_config_through_datamodule_with_workers(
    fake_nuscenes: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NUSCENES_ROOT", str(fake_nuscenes))
    overrides = ["data=nuscenes_multiview", "data.val_split=last", "data.val_scenes=1"]
    cfg = compose([*overrides, "data.batch_size=2", "data.num_workers=1"])
    dm = OmniDataModule(cfg.data)
    dm.setup()
    batch = next(iter(dm.train_dataloader()))
    assert batch["image"].shape == (2, 2, 6, 3, 448, 800)
    assert [b.shape for b in batch["boxes_3d"]] == [(1, 9), (1, 9)]
