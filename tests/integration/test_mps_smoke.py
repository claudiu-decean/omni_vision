"""TC27: a few training steps on Apple MPS (run locally; skipped where MPS is missing)."""

import re
import warnings
from pathlib import Path

import pytest

from omni_vision.cli.train import train
from omni_vision.config import compose

pytestmark = [pytest.mark.integration, pytest.mark.mps]

_FALLBACK = re.compile(r"operator '([^']+)' is not currently supported on the MPS backend")


def test_mps_smoke_train_steps(
    tiny_overrides: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:  # TC27
    cfg = compose(
        [
            *tiny_overrides,
            "trainer=mps",
            "trainer.log_every_n_steps=1",
            "+trainer.max_steps=5",
            "+trainer.limit_val_batches=0",
            "+trainer.enable_checkpointing=false",
        ]
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        module, trainer = train(cfg, out_dir=tmp_path)
    assert trainer.global_step == 5
    assert all(p.isfinite().all() for p in module.model.parameters())
    assert trainer.strategy.root_device.type == "mps"
    fallbacks = sorted({m.group(1) for w in caught if (m := _FALLBACK.search(str(w.message)))})
    with capsys.disabled():
        print(f"\nTC27 MPS ops that fell back to CPU: {fallbacks or 'none'}")
