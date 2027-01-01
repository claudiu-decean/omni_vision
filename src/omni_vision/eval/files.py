"""The files that an evaluation writes to its folder."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from PIL import Image

log = logging.getLogger("omni_vision.eval")

SUMMARY = "eval.json"


def write_files(
    out_dir: Path, summary: Mapping[str, Any], files: Mapping[str, Any]
) -> dict[str, Any]:
    """Replace the files of the evaluation that wrote ``out_dir`` before, perhaps of another
    checkpoint. ``files`` maps paths in ``out_dir`` to images or to content for JSON.

    Returns the summary as it is written to ``eval.json``, which also lists the files."""
    _remove_old_files(out_dir)
    for name, content in files.items():
        path = out_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, Image.Image):
            content.save(path)
        else:
            path.write_text(json.dumps(content))
    written = {**summary, "files": list(files)}
    (out_dir / SUMMARY).write_text(json.dumps(written, indent=2))
    return written


def _remove_old_files(out_dir: Path) -> None:
    """Only those that the old summary lists; anything else may be the user's."""
    try:
        names = json.loads((out_dir / SUMMARY).read_text()).get("files", [])
    except FileNotFoundError:
        return
    except ValueError:
        log.warning("%s is damaged, so older files are left in %s", SUMMARY, out_dir)
        return
    for path in (out_dir / name for name in names):
        if path.is_file() and path.resolve().is_relative_to(out_dir.resolve()):
            path.unlink()
