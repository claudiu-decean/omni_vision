import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from omni_vision.components import build
from omni_vision.config import compose
from omni_vision.core.errors import ConfigError, DatasetNotFoundError
from omni_vision.data.datamodule import OmniDataModule
from omni_vision.data.nuscenes import official_scenes

pytestmark = pytest.mark.integration


def _ds(root: Path, split: str = "train", **kw: Any) -> Any:
    cfg = {"name": "nuscenes", "root": str(root), "image_size": [32, 64], "val_scenes": 1, **kw}
    return build("dataset", cfg, split=split, seed=0)


def test_nuscenes_yields_only_camera_keyframes(fake_nuscenes: Path) -> None:  # TC28
    train, val = _ds(fake_nuscenes), _ds(fake_nuscenes, "val")
    assert (len(train), len(val)) == (2 * 2 * 6, 1 * 2 * 6)
    assert all(r.path.parts[-3] == "samples" for r in train.records)
    assert {r.meta["camera"][:4] for r in train.records} == {"CAM_"}
    assert train[0]["image"].shape == (3, 32, 64)


def test_nuscenes_camera_filter_configurable(fake_nuscenes: Path) -> None:  # TC29
    ds = _ds(fake_nuscenes, cameras=["CAM_FRONT"])
    assert {r.meta["camera"] for r in ds.records} == {"CAM_FRONT"}
    assert len(ds) == 4
    with pytest.raises(ConfigError, match=r"CAM_ROOF.*Available.*CAM_FRONT"):
        _ds(fake_nuscenes, cameras=["CAM_ROOF"])


def test_nuscenes_split_scene_disjoint(fake_nuscenes: Path) -> None:  # TC30
    scenes = {
        s: {r.meta["scene_token"] for r in _ds(fake_nuscenes, s).records} for s in ("train", "val")
    }
    assert scenes == {"train": {"scene0", "scene1"}, "val": {"scene2"}}  # last scenes by name


def _rename_scenes(root: Path, names: list[str]) -> None:
    table = root / "v1.0-mini" / "scene.json"
    rows = sorted(json.loads(table.read_text()), key=lambda r: str(r["token"]))
    table.write_text(json.dumps([{**r, "name": n} for r, n in zip(rows, names, strict=True)]))


def test_official_split_mini_and_trainval_counts(  # TC22
    fake_nuscenes: Path, caplog: pytest.LogCaptureFixture
) -> None:
    mini, full = official_scenes("v1.0-mini"), official_scenes("v1.0-trainval")
    assert (len(mini["train"]), mini["val"]) == (8, {"scene-0103", "scene-0916"})
    assert (len(full["train"]), len(full["val"])) == (700, 150)
    for split in (mini, full):
        assert not split["train"] & split["val"]
    # Checksums of the devkit's lists, so an edited scene list cannot go unnoticed.
    checksums = {
        hashlib.sha256("\n".join(sorted(scenes)).encode()).hexdigest()[:16]
        for split in (mini, full)
        for scenes in split.values()
    }
    assert checksums == {
        "c849f160715c4c6f",
        "12657200a28a6a68",
        "182d90e54953d7b0",
        "9c6d87239035bbd3",
    }

    _rename_scenes(fake_nuscenes, ["scene-0103", "scene-0061", "scene-0916"])
    scenes = {
        s: {r.meta["scene_token"] for r in _ds(fake_nuscenes, s, val_split="official").records}
        for s in ("train", "val")
    }
    assert scenes == {"train": {"scene1"}, "val": {"scene0", "scene2"}}
    assert "7 of the 8 official train scenes" in caplog.text


def test_official_split_rejects_other_data(fake_nuscenes: Path) -> None:
    with pytest.raises(ConfigError, match=r"none of the official.*val_split"):
        _ds(fake_nuscenes, val_split="official")  # scene-0000 to scene-0002
    with pytest.raises(ConfigError, match=r"data\.val_split.*official.*last.*'random'"):
        _ds(fake_nuscenes, val_split="random")
    with pytest.raises(ConfigError, match=r"no official split.*v1\.0-test"):
        official_scenes("v1.0-test")


@pytest.mark.parametrize("n", [0, 3])
def test_nuscenes_val_scenes_must_leave_both_splits(fake_nuscenes: Path, n: int) -> None:
    with pytest.raises(ConfigError, match="val_scenes"):
        _ds(fake_nuscenes, val_scenes=n)


def test_nuscenes_meta_fields_present(fake_nuscenes: Path) -> None:  # TC31
    assert _ds(fake_nuscenes, "val")[0]["meta"] == {
        "sample_token": "s2k0",
        "camera": "CAM_BACK",
        "scene_token": "scene2",
        "scene_description": "Rain, night 2",
    }


@pytest.mark.parametrize("broken", ["root", "table", "images"])
def test_nuscenes_missing_root_error_shows_layout_and_script(  # TC32
    fake_nuscenes: Path, broken: str
) -> None:
    root = fake_nuscenes
    if broken == "root":
        root = fake_nuscenes / "nope"
    elif broken == "table":
        (root / "v1.0-mini" / "sample.json").unlink()
    else:
        (root / "samples").rename(root / "elsewhere")
    with pytest.raises(DatasetNotFoundError) as err:
        _ds(root)
    msg = str(err.value)
    for part in (str(root), "v1.0-mini/", "samples/CAM_FRONT/", "download_nuscenes_mini.sh"):
        assert part in msg


def test_nuscenes_config_through_datamodule(
    fake_nuscenes: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NUSCENES_ROOT", str(fake_nuscenes))
    cfg = compose(["data=nuscenes_mini", "data.num_workers=0", "data.val_scenes=1"])
    dm = OmniDataModule(cfg.data)
    dm.setup()
    batch = next(iter(dm.train_dataloader()))
    assert batch["image"].shape == (16, 3, 256, 448)
    assert len(batch["meta"]) == 16
