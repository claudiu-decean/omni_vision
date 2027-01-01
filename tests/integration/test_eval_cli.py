import json
from pathlib import Path
from typing import Any

import mlflow
import pytest
import torch
from omegaconf import DictConfig
from PIL import Image

from omni_vision.cli.eval import run_eval
from omni_vision.cli.train import train
from omni_vision.components import build
from omni_vision.config import compose
from omni_vision.core.errors import ConfigError, MissingModalityError
from omni_vision.core.registry import REGISTRY
from omni_vision.eval.zero_shot import Prediction, ZeroShot, summarize
from omni_vision.training.checkpoint import load_student
from tests.doubles import MeanTask

pytestmark = pytest.mark.integration
SETS = {"time_of_day", "weather", "road"}


def _cfg(ckpt: Path, out: Path, *extra: str) -> DictConfig:
    base = [f"ckpt='{ckpt}'", f"out_dir='{out}'", "trainer=cpu", "logger=none"]
    return compose([*base, *extra], config_name="eval")


def test_zero_shot_returns_label_and_score_per_image(tiny_ckpt: Path) -> None:  # TC12
    teacher = build("teacher", {"name": "tiny_vit", "load_text": True})
    classify = ZeroShot(teacher, {"day": ["a day street"], "night": ["a night street", "dark"]})
    out = load_student(tiny_ckpt).model({"image": torch.rand(3, 3, 64, 128)})
    predictions = classify(out["distill_siglip2"]["summary"])
    assert len(predictions) == 3
    for p in predictions:
        assert p.label in {"day", "night"}
        assert 0.5 <= p.score <= 1
    # an image embedding equal to a prompt's embedding gets that label
    assert classify(teacher.encode_text(["a day street"]))[0].label == "day"


def test_agreement_counts_show_when_only_one_label_occurs() -> None:
    night, day = Prediction("night", 0.9), Prediction("day", 0.6)
    assert summarize([night, day], [night, night]) == {
        "top1_agreement": 0.5,
        "teacher_labels": {"night": 2},
        "student_labels": {"night": 1, "day": 1},
    }


def test_eval_writes_agreement_json_per_teacher(tiny_ckpt: Path, tmp_path: Path) -> None:  # TC42
    out = tmp_path / "eval"
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(tmp_path)  # MLflow writes its default artifact folder to the cwd
        result = run_eval(_cfg(tiny_ckpt, out, "logger=mlflow", f"logger.tracking_uri={uri}"))
        client = mlflow.MlflowClient(tracking_uri=uri)
        exp = client.get_experiment_by_name("omni_vision")
        assert exp is not None
        (run,) = client.search_runs([exp.experiment_id])
        files = {f.path for f in client.list_artifacts(run.info.run_id)}
    assert json.loads((out / "eval.json").read_text()) == result
    assert result["images"] == 4
    assert set(result["agreement"]) == {"dinov3", "siglip2"}
    for metrics in result["agreement"].values():
        assert set(metrics) == {"summary_cos_sim", "dense_cos_sim"}
        assert all(-1 <= v <= 1 for v in metrics.values())
    assert run.data.metrics["eval/dinov3/dense_cos_sim"] == pytest.approx(
        result["agreement"]["dinov3"]["dense_cos_sim"]
    )
    assert {"eval.json", "config.yaml", "pca"} <= files


def test_agreement_is_averaged_over_images_not_batches(tiny_ckpt: Path, tmp_path: Path) -> None:
    runs = [
        run_eval(_cfg(tiny_ckpt, tmp_path / str(b), f"+data.batch_size={b}", "pca_samples=0"))
        for b in (3, 4)  # 3 + 1 images, or 4 at once
    ]
    a, b = (r["agreement"]["siglip2"]["dense_cos_sim"] for r in runs)
    assert a == pytest.approx(b, abs=1e-5)


def test_eval_zero_shot_agreement_from_prompt_yaml(tiny_ckpt: Path, tmp_path: Path) -> None:  # TC43
    result: dict[str, Any] = run_eval(_cfg(tiny_ckpt, tmp_path / "eval"))
    assert set(result["zero_shot"]) == SETS
    for scores in result["zero_shot"].values():
        assert 0 <= scores["top1_agreement"] <= 1
        assert sum(scores["teacher_labels"].values()) == 4
    first = result["predictions"][0]
    assert (first["sample_token"], first["camera"]) == ("synthetic-val-0", "CAM_SYNTHETIC")
    assert set(first["road"]["student"]) == {"label", "score"}


def test_zero_shot_is_skipped_without_the_text_teacher(
    tiny_ckpt: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    result = run_eval(_cfg(tiny_ckpt, tmp_path / "eval", "prompts.teacher=clip"))
    assert result["zero_shot"] == {}
    assert "zero-shot is skipped" in caplog.text


@pytest.mark.parametrize("n", [0, 3])
def test_eval_writes_n_pca_images(tiny_ckpt: Path, tmp_path: Path, n: int) -> None:  # TC44
    (tmp_path / "eval" / "pca").mkdir(parents=True)
    (tmp_path / "eval" / "pca" / "900-old.png").touch()  # of an earlier evaluation
    run_eval(_cfg(tiny_ckpt, tmp_path / "eval", f"pca_samples={n}", "+data.batch_size=2"))
    names = sorted(p.name for p in (tmp_path / "eval").glob("pca/*.png"))
    assert names == [f"{i:03d}-{t}.png" for i in range(n) for t in ("dinov3", "siglip2")]
    for name in names:
        with Image.open(tmp_path / "eval" / "pca" / name) as img:
            assert img.size == (3 * 128, 64)


def _mixed_ckpt(tmp_path: Path, overrides: list[str]) -> Path:
    cfg = compose([*overrides, "+tasks.mean.name=mean", "trainer.max_epochs=1"])
    _, trainer = train(cfg, tmp_path / "run")
    # The label task needs an input that eval does not provide.
    path = tmp_path / "mixed.ckpt"
    trainer.save_checkpoint(path)
    ckpt = torch.load(path, weights_only=True)
    ckpt["hyper_parameters"]["tasks"]["mean"]["requires"] = ["image", "ego2img"]
    torch.save(ckpt, path)
    return path


def test_eval_runs_only_the_heads_that_have_a_teacher(
    tiny_overrides: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(REGISTRY._items["task"], "mean", MeanTask)
    ckpt = _mixed_ckpt(tmp_path, tiny_overrides)
    result = run_eval(_cfg(ckpt, tmp_path / "eval", "~eval@prompts"))
    assert set(result["agreement"]) == {"dinov3", "siglip2"}


def test_eval_without_any_teacher_is_rejected(
    tiny_overrides: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(REGISTRY._items["task"], "mean", MeanTask)
    ckpt = _mixed_ckpt(
        tmp_path, [*tiny_overrides, "~tasks.distill_dinov3", "~tasks.distill_siglip2"]
    )
    with pytest.raises(ConfigError, match="no task with a teacher"):
        run_eval(_cfg(ckpt, tmp_path / "eval", "~eval@prompts"))


def test_eval_rejects_a_teacher_task_whose_modality_is_missing(
    tiny_ckpt: Path, tmp_path: Path
) -> None:
    ckpt = torch.load(tiny_ckpt, weights_only=True)
    ckpt["hyper_parameters"]["tasks"]["distill_dinov3"]["requires"] = ["image", "lidar"]
    path = tmp_path / "needs_lidar.ckpt"
    torch.save(ckpt, path)
    with pytest.raises(MissingModalityError, match="distill_dinov3"):
        run_eval(_cfg(path, tmp_path / "eval"))
