"""Fail if the built wheel does not ship the Hydra config tree and data files."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

REQUIRED = (
    "omni_vision/configs/config.yaml",
    "omni_vision/configs/pipeline.yaml",
    "omni_vision/configs/experiment/poc_distill.yaml",
    "omni_vision/data/nuscenes_splits.json",
)


def main(dist: str) -> int:
    wheels = sorted(Path(dist).glob("omni_vision-*.whl"), key=lambda w: w.stat().st_mtime)
    if not wheels:
        print(f"no omni_vision wheel in {dist}")
        return 1
    names = set(zipfile.ZipFile(wheels[-1]).namelist())
    missing = [r for r in REQUIRED if r not in names]
    if missing:
        print(f"{wheels[-1].name} is missing {missing}")
        return 1
    print(f"{wheels[-1].name} ships the config tree and data files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "dist"))
