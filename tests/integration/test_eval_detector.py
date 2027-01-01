"""``cli.eval`` for a detector: scores, the nuScenes results file and BEV images."""

import json
import logging
import math
from pathlib import Path
from typing import Any

import mlflow
import pytest
import torch
from PIL import Image

from omni_vision.cli.eval import run_eval
from omni_vision.cli.export import export
from omni_vision.cli.train import train
from omni_vision.config import compose
from omni_vision.core.boxes import DETECTION_CLASSES
from omni_vision.core.errors import ConfigError
from omni_vision.core.geometry import quaternion_matrix, rigid_transform
from omni_vision.data.synthetic_multiview import SyntheticMultiviewDataset
from omni_vision.eval.detection import to_nuscenes
from omni_vision.eval.files import write_files
from omni_vision.tasks.detect_3d import Detect3DTask
from omni_vision.utils.bev_image import draw_bev
from tests.integration.test_detector_train import BEVFORMER, TINY

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def detector(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("detector")
    small = ["data.num_train=2", "data.history=[-1]", "trainer.max_epochs=1"]
    train(compose([*TINY, *BEVFORMER, *small]), out)
    return out / "checkpoints/last.ckpt"


def _eval(ckpt: Path, out: Path, *extra: str) -> dict[str, Any]:
    base = [f"ckpt='{ckpt}'", f"out_dir='{out}'", "trainer=cpu", "logger=none"]
    return run_eval(compose([*base, *extra], config_name="eval"))


def _perfect(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Detections that equal the labels of the validation samples."""
    data = SyntheticMultiviewDataset(split="val", num_val=4, seed=int(compose(TINY).seed))
    samples = [data[i] for i in range(4)]
    left = iter(samples)

    def detections(self: Detect3DTask, out: Any) -> list[dict[str, torch.Tensor]]:
        found = [next(left) for _ in out["logits"][-1]]
        return [
            {
                "boxes": s["boxes_3d"],
                "labels": s["labels_3d"],
                "scores": torch.linspace(0.9, 0.5, len(s["labels_3d"])),
            }
            for s in found
        ]

    monkeypatch.setattr(Detect3DTask, "detections", detections)
    return samples


def test_eval_detector_writes_metrics_results_and_bev_images(
    detector: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # TC43
    samples = _perfect(monkeypatch)
    result = _eval(detector, tmp_path, "bev_samples=3")
    assert json.loads((tmp_path / "eval.json").read_text()) == result
    assert result["samples"] == 4
    scores = result["detection"]["detect_3d"]
    present = {int(c) for s in samples for c in s["labels_3d"]}
    for c in present:
        assert scores[f"AP_{DETECTION_CLASSES[c]}"] == pytest.approx(1.0)

    written = json.loads((tmp_path / "results_detect_3d.json").read_text())
    assert written["meta"]["use_camera"] is True
    assert written["meta"]["use_lidar"] is False
    assert set(written["results"]) == {s["meta"]["sample_token"] for s in samples}
    for s in samples:
        entries = written["results"][s["meta"]["sample_token"]]
        assert len(entries) == len(s["boxes_3d"])
        drive = s["meta"]["global_from_ego"][0][3]  # the synthetic car only drives along x
        for entry, box, label in zip(entries, s["boxes_3d"], s["labels_3d"], strict=True):
            x, y, z = box[:3].tolist()
            assert entry["translation"] == pytest.approx([x + drive, y, z], abs=1e-5)
            assert entry["size"] == pytest.approx(box[3:6].tolist())
            assert entry["velocity"] == pytest.approx(box[7:].tolist())
            assert entry["detection_name"] == DETECTION_CLASSES[int(label)]
            assert entry["attribute_name"] == ""
    images = sorted((tmp_path / "bev").iterdir())
    assert [p.name for p in images] == [f"{i:03d}-detect_3d.png" for i in range(3)]
    with Image.open(images[0]) as image:
        assert image.size == (480, 480)


def test_the_real_detections_are_written(detector: Path, tmp_path: Path) -> None:
    _eval(detector, tmp_path, "bev_samples=0", "+data.num_val=2")
    written = json.loads((tmp_path / "results_detect_3d.json").read_text())["results"]
    assert len(written) == 2
    for entries in written.values():
        values = [e["detection_score"] for e in entries]
        assert values == sorted(values, reverse=True)
        assert 0 < len(values) <= 500
    assert not (tmp_path / "bev").exists()


def test_boxes_are_written_in_the_global_frame() -> None:
    # The car looks along global y and is pitched, as on a slope.
    turn = [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]
    slope = [math.cos(0.1), 0.0, math.sin(0.1), 0.0]
    pose = rigid_transform(turn, [100.0, 200.0, 5.0]) @ rigid_transform(slope, [0.0, 0.0, 0.0])
    found = {
        "boxes": torch.tensor([[10.0, 2.0, 1.0, 2.0, 4.0, 1.5, 2.5, 3.0, 1.0]]).repeat(501, 1),
        "labels": torch.ones(501, dtype=torch.long),
        "scores": torch.linspace(0.1, 0.9, 501),
    }
    entries = to_nuscenes(found, {"sample_token": "a", "global_from_ego": pose.tolist()})
    assert len(entries) == 500
    assert entries[0]["detection_score"] == pytest.approx(0.9)
    center = pose @ torch.tensor([10.0, 2.0, 1.0, 1.0], dtype=torch.float64)
    assert entries[0]["translation"] == pytest.approx(center[:3].tolist())
    forward = torch.tensor([math.cos(2.5), math.sin(2.5), 0.0], dtype=torch.float64)
    got = quaternion_matrix(entries[0]["rotation"])
    torch.testing.assert_close(got[:, 0], pose[:3, :3] @ forward)
    torch.testing.assert_close(got[:, 2], pose[:3, 2])
    velocity = pose[:3, :3] @ torch.tensor([3.0, 1.0, 0.0], dtype=torch.float64)
    assert entries[0]["velocity"] == pytest.approx(velocity[:2].tolist())


def test_only_the_better_detections_are_drawn(
    detector: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    samples, drawn = _perfect(monkeypatch), []

    def draw(found: Any, truth: Any, pc_range: Any) -> Image.Image:
        drawn.append((len(found["boxes"]), len(found["labels"]), len(truth["boxes"])))
        return Image.new("RGB", (4, 4))

    monkeypatch.setattr("omni_vision.eval.detection.draw_bev", draw)
    _eval(detector, tmp_path, "bev_samples=4", "bev_score=0.8")
    scores = [torch.linspace(0.9, 0.5, len(s["labels_3d"])) for s in samples]
    kept = [int((s >= 0.8).sum()) for s in scores]
    assert sum(kept) < sum(map(len, scores))
    assert drawn == [(k, k, len(s)) for k, s in zip(kept, scores, strict=True)]


def test_bev_image_shows_boxes_where_they_are() -> None:
    nothing = {"boxes": torch.zeros(0, 9), "labels": torch.zeros(0, dtype=torch.long)}
    # 4 m wide and 2 m long, 10 m ahead and 5 m to the left, turned to look left.
    box = torch.tensor([[10.0, 5.0, 0.0, 4.0, 2.0, 1.0, math.pi / 2, 0.0, 0.0]])
    one = {"boxes": box, "labels": torch.tensor([0])}
    area = (-20.0, -20.0, -3.0, 20.0, 20.0, 5.0)
    truth = draw_bev(nothing, one, area)
    empty = draw_bev(nothing, nothing, area)
    changed = [
        (x, y)
        for x in range(400)
        for y in range(400)
        if truth.getpixel((x, y)) != empty.getpixel((x, y))
    ]
    xs, ys = zip(*changed, strict=True)
    # Left is left and ahead is up: y from 4 to 6 m, x from 8 to 12 m.
    assert (min(xs), max(xs)) == pytest.approx((140, 160), abs=2)
    assert (min(ys), max(ys)) == pytest.approx((80, 120), abs=2)
    assert truth.getpixel((145, 100)) == (0, 0, 0)  # towards the front
    assert truth.getpixel((155, 100)) == empty.getpixel((155, 100))
    assert draw_bev(one, nothing, area).getpixel((145, 100)) == (255, 158, 0)


def test_data_that_does_not_fit_the_detector_is_refused(detector: Path, tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"data\.cameras is 4.*trained with 3"):
        _eval(detector, tmp_path, "+data.cameras=4")
    with pytest.raises(ConfigError, match=r"data\.history is \[-2\].*trained with \[-1\]"):
        _eval(detector, tmp_path, "+data.history=[-2]")


@pytest.mark.filterwarnings("ignore:Checkpoint directory")
def test_earlier_frames_may_be_listed_in_any_order(tmp_path: Path) -> None:
    small = ["data.num_train=2", "trainer.max_epochs=1", "data.history=[-1,-2]"]
    train(compose([*TINY, *BEVFORMER, *small]), tmp_path)
    last = tmp_path / "checkpoints/last.ckpt"
    small[1:] = ["trainer.max_epochs=2", "data.history=[-2,-1]", f"ckpt_path='{last}'"]
    train(compose([*TINY, *BEVFORMER, *small]), tmp_path)
    _eval(last, tmp_path / "eval", "+data.history=[-1,-2]", "bev_samples=0")


def test_data_without_samples_or_with_unknown_classes_is_refused(
    detector: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _eval(detector, tmp_path, "bev_samples=1")
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}
    with pytest.raises(ConfigError, match="no validation samples"):
        _eval(detector, tmp_path, "+data.num_val=0")
    get = SyntheticMultiviewDataset.__getitem__

    def unknown(self: SyntheticMultiviewDataset, index: int) -> Any:
        sample = get(self, index)
        return {**sample, "labels_3d": torch.full_like(sample["labels_3d"], 4)}

    monkeypatch.setattr(SyntheticMultiviewDataset, "__getitem__", unknown)
    with pytest.raises(ValueError, match=r"detect_3d\.num_classes is 3.*label 4"):
        _eval(detector, tmp_path)
    assert {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")} == before


def test_only_files_of_the_earlier_evaluation_are_removed(detector: Path, tmp_path: Path) -> None:
    out = tmp_path / "eval"
    _eval(detector, out, "bev_samples=3")
    mine = ["results_summary.json", "notes.json", "bev/007-mine.png", "pca/000-dinov3.png"]
    (out / "pca").mkdir()
    for name in mine:
        (out / name).touch()
    (tmp_path / "outside.png").touch()
    summary = json.loads((out / "eval.json").read_text())
    images = [f"bev/{i:03d}-detect_3d.png" for i in range(3)]
    assert sorted(summary["files"]) == sorted([*images, "results_detect_3d.json"])
    summary["files"] += ["pca/gone.png", "../outside.png", str(tmp_path / "outside.png"), "bev"]
    (out / "eval.json").write_text(json.dumps(summary))

    _eval(detector, out, "bev_samples=1")
    found = {str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()}
    assert found == {*mine, images[0], "results_detect_3d.json", "eval.json"}
    assert (tmp_path / "outside.png").exists()


@pytest.mark.parametrize(
    ("old", "damaged"),
    [
        ("{", True),
        ("[1]", True),
        ('{"files": null}', True),
        ('{"files": "a"}', True),
        ('{"files": {"a": 1}}', True),
        ('{"files": ["a", 3]}', True),
        ('{"ckpt": "x"}', False),  # from before the files were listed
        ('{"files": ["eval.json", "b"]}', False),
    ],
)
def test_nothing_is_removed_that_is_not_surely_listed(
    old: str, damaged: bool, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "a").touch()
    (tmp_path / "eval.json").write_text(old)
    result = write_files(tmp_path, {"samples": 1}, {"c/b.json": [1]})
    assert result == {"samples": 1, "files": ["c/b.json"]}
    assert json.loads((tmp_path / "eval.json").read_text()) == result
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a", "c", "eval.json"]
    assert ("is damaged" in caplog.text) == damaged


def test_a_stop_while_writing_keeps_the_earlier_evaluation(tmp_path: Path) -> None:
    write_files(tmp_path, {"run": 1}, {"old.json": 1, "same.json": 1})
    with pytest.raises(TypeError):
        write_files(tmp_path, {"run": 2}, {"same.json": 2, "new.json": 2, "bad.json": object()})
    found = {p.name: json.loads(p.read_text()) for p in tmp_path.iterdir()}
    summary = {"run": 1, "files": ["old.json", "same.json"]}
    assert found == {"old.json": 1, "same.json": 1, "eval.json": summary}


def test_the_summary_is_replaced_last(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    moved = []
    replace = Path.replace

    def record(self: Path, target: Path) -> Path:
        moved.append(target.name)
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", record)
    write_files(tmp_path, {}, {"a.json": 1, "b.json": 1})
    assert moved == ["a.json", "b.json", "eval.json"]


def test_a_name_that_differs_only_in_case_is_not_removed(tmp_path: Path) -> None:
    write_files(tmp_path, {}, {"results_Det.json": 1})
    write_files(tmp_path, {}, {"results_det.json": 2})
    assert json.loads((tmp_path / "results_det.json").read_text()) == 2


@pytest.mark.parametrize("name", ["a\0b", "a" * 5000, "loop"])
def test_a_file_that_cannot_be_removed_does_not_stop_the_evaluation(
    name: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "loop").symlink_to("loop")
    (tmp_path / "old.json").touch()
    (tmp_path / "eval.json").write_text(json.dumps({"files": [name, "old.json"]}))
    write_files(tmp_path, {}, {"new.json": 1})
    assert (tmp_path / "new.json").exists()
    assert not (tmp_path / "old.json").exists()
    assert ("Could not remove" in caplog.text) == (len(name) > 1000)


def test_the_tracker_gets_the_images_but_not_the_large_results(
    detector: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # MLflow writes its default artifact folder to the cwd
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    tracker = ["logger=mlflow", f"logger.tracking_uri={uri}"]
    _eval(detector, tmp_path / "eval", "bev_samples=1", *tracker)
    client = mlflow.MlflowClient(tracking_uri=uri)
    exp = client.get_experiment_by_name("omni_vision")
    assert exp is not None
    (run,) = client.search_runs([exp.experiment_id])
    found = {f.path for d in (None, "bev") for f in client.list_artifacts(run.info.run_id, d)}
    assert found == {"config.yaml", "eval.json", "bev", "bev/000-detect_3d.png"}


def test_the_chosen_weights_are_evaluated(tmp_path: Path) -> None:
    small = ["data.num_train=8", "trainer.max_epochs=1", "ema_decay=0.99", "optim.lr=1e-2"]
    train(compose([*TINY, *BEVFORMER, *small]), tmp_path)
    found = {}
    for weights in ("ema", "raw", "auto"):
        out = tmp_path / weights
        _eval(tmp_path / "checkpoints/last.ckpt", out, f"weights={weights}", "bev_samples=0")
        found[weights] = json.loads((out / "results_detect_3d.json").read_text())["results"]
    assert found["ema"] != found["raw"]
    assert found["auto"] == found["ema"]


def test_classes_stay_with_their_scores() -> None:
    found = {
        "boxes": torch.arange(27.0).view(3, 9),
        "labels": torch.tensor([0, 1, 2]),
        "scores": torch.tensor([0.5, 0.9, 0.1]),
    }
    entries = to_nuscenes(found, {"sample_token": "a", "global_from_ego": torch.eye(4).tolist()})
    got = [(e["detection_name"], e["translation"][0]) for e in entries]
    assert got == [(DETECTION_CLASSES[i], 9.0 * i) for i in (1, 0, 2)]


def test_scores_on_training_data_are_called_too_good(
    detector: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(
        "omni_vision.cli.train.leaks", lambda run, cfg: ["scene-1"] * (cfg["data"]["num_val"] == 2)
    )
    with caplog.at_level(logging.WARNING):
        _eval(detector, tmp_path, "bev_samples=0")
        assert "too good" not in caplog.text
        _eval(detector, tmp_path, "bev_samples=0", "+data.num_val=2")
    assert "the checkpoint was trained on data that this run validates on" in caplog.text


def test_fp16_export_of_a_detector_is_rejected(  # TC10
    detector: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.platform", "darwin")  # it stops before anything needs macOS
    ckpt = [f"ckpt='{detector}'", f"out_dir='{tmp_path}'", "format=coreml", "precision=fp16"]
    with pytest.raises(ConfigError, match=r"detector.*fp32"):
        export(compose(ckpt, config_name="export"))
    assert not list(tmp_path.iterdir())
