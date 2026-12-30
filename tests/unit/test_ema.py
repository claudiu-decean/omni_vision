from pathlib import Path

import pytest
import torch

from omni_vision.cli.train import train
from omni_vision.config import compose
from omni_vision.core.errors import ConfigError
from omni_vision.training.checkpoint import load_student
from omni_vision.training.ema import StudentEMA


@pytest.mark.filterwarnings("ignore:The dirpath has changed:UserWarning")
def test_ema_tracks_student_only_and_round_trips_through_checkpoint(  # TC63
    tiny_overrides: list[str], tmp_path: Path
) -> None:
    overrides = [*tiny_overrides, "trainer.max_epochs=1", "ema_decay=0.5", "pca_images=0"]
    seen: dict[str, torch.Tensor] = {}
    layer = "neck.lat16.weight"

    class Spy(StudentEMA):  # runs after the real EMA callback has swapped the weights in
        def __init__(self) -> None:
            super().__init__(0.5)

        def on_validation_start(self, trainer, pl_module) -> None:  # type: ignore[no-untyped-def]
            seen["validated"] = pl_module.model.state_dict()[layer].clone()

        def on_save_checkpoint(self, *_) -> None:  # type: ignore[no-untyped-def]
            """Leave the checkpoint to the real EMA callback."""

    module, trainer = train(compose(overrides), tmp_path / "a", callbacks=[Spy()])
    ema = next(c for c in trainer.callbacks if type(c) is StudentEMA)  # type: ignore[attr-defined]
    raw = module.model.state_dict()
    assert set(ema.shadow) == set(raw)  # student keys only, no teachers
    assert not torch.equal(ema.shadow[layer], raw[layer])
    torch.testing.assert_close(seen["validated"], ema.shadow[layer])  # validated on the average

    path = tmp_path / "a" / "checkpoints" / "last.ckpt"
    for weights, want in (("auto", ema.shadow), ("ema", ema.shadow), ("raw", raw)):
        got = load_student(path, weights=weights).model.state_dict()  # type: ignore[arg-type]
        torch.testing.assert_close(got[layer], want[layer])

    resumed = [*overrides, f"ckpt_path='{path}'"]  # already at max_epochs: loads, trains nothing
    _, trainer = train(compose(resumed), tmp_path / "b")
    again = next(c for c in trainer.callbacks if type(c) is StudentEMA)  # type: ignore[attr-defined]
    torch.testing.assert_close(again.shadow[layer], ema.shadow[layer])


def test_ema_weights_required_but_absent(tiny_ckpt: Path) -> None:
    with pytest.raises(ConfigError, match="no EMA weights"):
        load_student(tiny_ckpt, weights="ema")


@pytest.mark.parametrize("decay", [0.0, 1.0])
def test_ema_decay_range(decay: float) -> None:
    with pytest.raises(ConfigError, match="ema_decay"):
        StudentEMA(decay)
