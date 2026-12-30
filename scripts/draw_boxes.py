"""Draw the 3D boxes of dataset samples on their images, to check the calibration by eye.

    uv run --extra cpu python scripts/draw_boxes.py data=nuscenes_multiview index=[0,40]

Writes ``outputs/boxes/<split>-<index>-t<frame>.jpg``. Keep nuScenes images out of the repo.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, cast

from omegaconf import OmegaConf

from omni_vision.components import build
from omni_vision.config import compose
from omni_vision.utils.draw import draw_sample

OPTIONS = {"index": [0], "split": "train", "out": "outputs/boxes"}


def main(overrides: list[str]) -> None:
    cfg = compose([f"+{k}={v}" for k, v in OPTIONS.items()] + overrides)
    data = cast(dict[str, Any], OmegaConf.to_container(cfg.data, resolve=True))
    data = {k: v for k, v in data.items() if k not in ("batch_size", "num_workers")}
    dataset = build("dataset", {**data, "augment": False}, path="data", split=cfg.split, seed=0)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in cfg.index:
        sample = dataset[i]
        for t in range(len(sample["image"])):
            path = out / f"{cfg.split}-{i:04d}-t{t - len(sample['image']) + 1}.jpg"
            draw_sample(sample, t).save(path, quality=90)
            print(path)


if __name__ == "__main__":
    main(sys.argv[1:])
