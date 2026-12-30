from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image

from omni_vision.cli.train import train
from omni_vision.config import compose
from omni_vision.training import module as module_mod
from omni_vision.utils.pca import pca_rgb


def test_throughput_and_memory_logged(  # TC58
    tiny_overrides: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module_mod, "mem_gb", lambda _: 1.5)
    _, trainer = train(compose([*tiny_overrides, "trainer.max_epochs=1"]), tmp_path)
    assert trainer.callback_metrics["throughput_img_s"] > 0
    assert trainer.callback_metrics["mem_gb"] == 1.5
    assert "lr" in trainer.callback_metrics


def test_non_finite_loss_stops_run_naming_task(  # TC60
    tiny_overrides: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from omni_vision.tasks.distill import DistillFeatureTask

    original = DistillFeatureTask.loss

    def broken(self: Any, out: Any, target: Any) -> dict[str, torch.Tensor]:
        parts = original(self, out, target)
        if self.teacher == "siglip2":
            parts = {**parts, "loss": parts["loss"] * float("nan")}
        return parts

    monkeypatch.setattr(DistillFeatureTask, "loss", broken)
    cfg = compose([*tiny_overrides, "+trainer.num_sanity_val_steps=0"])
    with pytest.raises(FloatingPointError, match="step 0: train/distill_siglip2/loss") as err:
        train(cfg, tmp_path)
    assert "distill_dinov3" not in str(err.value)


def test_pca_images_written_per_epoch_and_task(tiny_overrides: list[str], tmp_path: Path) -> None:
    train(compose([*tiny_overrides, "trainer.max_epochs=2", "pca_images=3"]), tmp_path)
    names = sorted(p.name for p in (tmp_path / "pca").iterdir())
    assert names == [f"epoch00{e}-distill_{t}.png" for e in (0, 1) for t in ("dinov3", "siglip2")]
    with Image.open(tmp_path / "pca" / names[0]) as img:
        assert img.size == (3 * 128, 3 * 64)  # image | teacher | student, three samples


def test_pca_uses_one_colour_space_and_leaves_the_rng_alone() -> None:
    ref = torch.randn(16, 4, 8)
    state = torch.get_rng_state()
    a, same, shifted = pca_rgb(ref, ref.clone(), ref * 0.5)
    assert torch.equal(torch.get_rng_state(), state)
    assert a.shape == (3, 4, 8)
    assert a.min() == 0
    assert a.max() == 1
    torch.testing.assert_close(a, same)
    assert not torch.allclose(a, shifted)
