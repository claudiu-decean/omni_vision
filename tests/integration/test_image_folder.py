from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from omni_vision.components import build
from omni_vision.core.errors import ConfigError, DatasetNotFoundError

pytestmark = pytest.mark.integration


def _ds(root: Path, split: str = "train", **kw: Any) -> Any:
    cfg = {"name": "image_folder", "root": str(root), "image_size": [32, 64], **kw}
    return build("dataset", cfg, split=split, seed=0)


def test_image_folder_yields_images_and_empty_raises(tmp_path: Path) -> None:  # TC33
    root = tmp_path / "images"
    with pytest.raises(DatasetNotFoundError, match="images"):
        _ds(root)
    (root / "sub").mkdir(parents=True)
    (root / "notes.txt").write_text("not an image")
    with pytest.raises(ValueError, match="at least 2"):
        _ds(root)
    for i, ext in enumerate(["jpg", "JPEG", "png", "jpg", "png"]):
        Image.new("L", (40, 90)).save(root / ("sub" if i % 2 else "") / f"{i}.{ext}")
    train, val = _ds(root, val_fraction=0.2), _ds(root, "val", val_fraction=0.2)
    assert (len(train), len(val)) == (4, 1)
    tokens = {r.meta["sample_token"] for d in (train, val) for r in d.records}
    assert tokens == {"0.jpg", "sub/1.JPEG", "2.png", "sub/3.jpg", "4.png"}
    assert train[0]["image"].shape == (3, 32, 64)  # portrait grayscale in, wide RGB out


@pytest.mark.parametrize("fraction", [0.0, 1.0])
def test_image_folder_rejects_bad_val_fraction(tmp_path: Path, fraction: float) -> None:
    with pytest.raises(ConfigError, match="val_fraction"):
        _ds(tmp_path, val_fraction=fraction)
