"""A detector stage is tried on one sample before the pipeline starts."""

from pathlib import Path
from typing import Any

import pytest
import torch
from omegaconf import open_dict

from omni_vision.cli.train import train
from omni_vision.config import compose
from omni_vision.core.errors import ConfigError
from omni_vision.data.synthetic_multiview import SyntheticMultiviewDataset
from omni_vision.pipeline.plan import load_plan

DETECTOR = [
    "experiment=bevformer_v2",
    "model.encoders.image.model_name=convnext_atto",
    "model.encoders.image.pretrained=false",
    "model.neck.out_channels=16",
    "model.bev_encoder.out_channels=16",
    "model.bev_encoder.bev_size=[6,6]",
    "model.bev_encoder.num_layers=1",
    "model.bev_encoder.num_cameras=3",
    "tasks.detect_3d.num_classes=3",
    "tasks.detect_3d.head.num_queries=5",
    "tasks.detect_3d.head.num_layers=1",
    "data=synthetic_multiview",
    "data.history=[]",
    "data.num_train=2",
    "data.num_val=2",
    "trainer=cpu",
    "trainer.max_epochs=1",
    "logger=none",
]


def _plan(*changes: str, **stage: Any) -> list[Any]:
    cfg = compose(["pipeline=tiny"], config_name="pipeline")
    with open_dict(cfg):
        cfg.common = []
        cfg.stages = {"detector": {"overrides": [*DETECTOR, *changes], **stage}}
        if "init" in stage:
            cfg.stages["first"] = {"ckpt": stage["init"]["from"]}
            cfg.stages.detector.init["from"] = "first"
    return load_plan(cfg)


def test_a_detector_stage_that_fits_its_data_is_accepted() -> None:
    assert len(_plan()) == 1
    assert len(_plan("tasks.detect_3d.num_classes=10")) == 1  # more classes than the data has


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (["data=synthetic", "~data.history"], r"\[B,T,N,3,H,W\]|ego2img"),
        (["tasks.detect_3d.num_classes=2"], r"tasks\.detect_3d\.num_classes is 2.*3 classes"),
        (["data.cameras=4"], r"num_cameras is 3, got 4"),
    ],
)
def test_a_detector_stage_that_does_not_fit_its_data_is_refused(
    changes: list[str], message: str
) -> None:
    with pytest.raises(ConfigError, match=rf"(?s)stages\.detector.*({message})"):
        _plan(*changes)


def test_a_detector_stage_needs_labeled_boxes(monkeypatch: pytest.MonkeyPatch) -> None:
    whole = SyntheticMultiviewDataset.__getitem__

    def without_boxes(self: SyntheticMultiviewDataset, i: int) -> dict[str, Any]:
        return {k: v for k, v in whole(self, i).items() if k != "boxes_3d"}

    monkeypatch.setattr(SyntheticMultiviewDataset, "__getitem__", without_boxes)
    with pytest.raises(ConfigError, match=r"stages\.detector: tasks\.detect_3d needs 'boxes_3d'"):
        _plan()


@pytest.fixture
def detector_ckpt(tmp_path: Path) -> Path:
    train(compose(DETECTOR), tmp_path)
    return tmp_path / "checkpoints" / "last.ckpt"


def _with_other_cameras(path: Path) -> Path:
    """The same checkpoint, as if its three cameras had been others."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    for data in (ckpt["hyper_parameters"]["data"], ckpt["data_history"][-1]["data"]):
        data["cameras"] = ["CAM_2", "CAM_0", "CAM_1"]
    changed = path.with_name("other.ckpt")
    torch.save(ckpt, changed)
    return changed


@pytest.mark.filterwarnings("ignore:The dirpath has changed")  # resumed in another folder
def test_a_camera_embedding_stays_with_its_cameras(detector_ckpt: Path, tmp_path: Path) -> None:
    other = _with_other_cameras(detector_ckpt)
    message = r"data\.cameras.*CAM_2"

    def init(path: Path, module: str) -> dict[str, Any]:
        return {"init": {"from": str(path), "modules": [module]}}

    assert len(_plan(**init(detector_ckpt, "bev_encoder"))) == 2
    assert len(_plan(**init(other, "encoders.image"))) == 2
    with pytest.raises(ConfigError, match=message):
        _plan(**init(other, "bev_encoder"))
    same = [*DETECTOR, f"ckpt_path='{detector_ckpt}'", "trainer.max_epochs=2"]
    assert train(compose(same), tmp_path / "same")[1].global_step == 2
    with pytest.raises(ConfigError, match=message):
        train(
            compose([*DETECTOR, f"init.ckpt='{other}'", "init.modules=[bev_encoder]"]),
            tmp_path / "a",
        )
    with pytest.raises(ConfigError, match=message):
        train(compose([*DETECTOR, f"ckpt_path='{other}'", "trainer.max_epochs=2"]), tmp_path / "b")
