"""The files that an evaluation writes to its folder."""

from __future__ import annotations

from pathlib import Path

IMAGE_FOLDERS = ("pca", "bev")


def remove_old_files(out_dir: Path) -> None:
    """Remove what an earlier evaluation wrote, perhaps of another checkpoint."""
    for folder in IMAGE_FOLDERS:
        for image in (out_dir / folder).glob("[0-9][0-9][0-9]-*.png"):
            image.unlink()
        if (out_dir / folder).is_dir() and not any((out_dir / folder).iterdir()):
            (out_dir / folder).rmdir()
    for results in out_dir.glob("results_*.json"):
        results.unlink()
