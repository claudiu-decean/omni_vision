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
    """Write ``files``, which maps paths in ``out_dir`` to images or to content for JSON.

    Returns the summary as it is written to ``eval.json``, which also lists the files. Those that
    the summary before it lists are removed: they may belong to another checkpoint. Files with the
    same name are replaced, and all others stay.
    """
    old = _listed(out_dir / SUMMARY)
    for name, content in files.items():
        path = out_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, Image.Image):
            content.save(path)
        else:
            path.write_text(json.dumps(content))
    written = {**summary, "files": list(files)}
    new = out_dir / f"{SUMMARY}.tmp"
    new.write_text(json.dumps(written, indent=2))
    new.replace(out_dir / SUMMARY)
    kept = {(out_dir / name).resolve() for name in (*files, SUMMARY)}
    for path in (out_dir / name for name in old):
        inside = path.resolve().is_relative_to(out_dir.resolve())
        if path.is_file() and inside and path.resolve() not in kept:
            path.unlink()
    return written


def _listed(summary: Path) -> list[str]:
    """The files that an earlier evaluation wrote; none if its summary cannot be trusted."""
    try:
        data = json.loads(summary.read_text())
    except FileNotFoundError:
        return []
    except ValueError:
        data = None
    names = data.get("files", []) if isinstance(data, dict) else None
    if isinstance(names, list) and all(isinstance(name, str) for name in names):
        return names
    log.warning("%s is damaged, so the files of that evaluation are not removed", summary)
    return []
