"""The files that an evaluation writes to its folder."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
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
    same name are replaced, and all others stay. Nothing changes before all files are complete.
    """
    old = _listed(out_dir / SUMMARY)
    written = {**summary, "files": list(files)}
    with TemporaryDirectory(dir=out_dir, prefix=".eval-") as tmp:
        staged = []
        for i, (name, content) in enumerate([*files.items(), (SUMMARY, written)]):
            path = Path(tmp) / f"{i}{Path(name).suffix}"
            if isinstance(content, Image.Image):
                content.save(path)
            else:
                path.write_text(json.dumps(content, indent=2 if name == SUMMARY else None))
            staged.append((path, out_dir / name))
        for path, target in staged:
            target.parent.mkdir(parents=True, exist_ok=True)
            path.replace(target)
    new = [target for _, target in staged]
    for name in old:
        try:
            _remove(out_dir / name, out_dir, new)
        except (OSError, ValueError, RuntimeError) as error:
            log.warning("Could not remove %.200r of the earlier evaluation: %.200s", name, error)
    return written


def _remove(path: Path, out_dir: Path, new: list[Path]) -> None:
    """Remove a file in ``out_dir``, unless it is one of ``new`` under any name."""
    if not path.is_file() or not path.resolve().is_relative_to(out_dir.resolve()):
        return
    # Names that differ only in case can be one file, which comparing paths would not show.
    if not any(path.samefile(other) for other in new):
        path.unlink()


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
