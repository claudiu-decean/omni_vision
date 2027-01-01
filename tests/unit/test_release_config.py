"""A release must also change the version in ``uv.lock``."""

import json
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parents[2]


def _toml(name: str) -> dict[str, Any]:
    return tomllib.loads((ROOT / name).read_text())


def test_release_please_updates_the_lock_file() -> None:
    project = _toml("pyproject.toml")["project"]
    config = json.loads((ROOT / "release-please-config.json").read_text())
    assert {
        "type": "toml",
        "path": "uv.lock",
        # release-please wraps each TOML value, hence `.value`
        "jsonpath": f"$.package[?(@.name.value=='{project['name']}')].version",
    } in config["packages"]["."]["extra-files"]


def test_the_lock_file_has_the_version_of_the_project() -> None:
    project = _toml("pyproject.toml")["project"]
    locked = [p for p in _toml("uv.lock")["package"] if p["name"] == project["name"]]
    assert [p["version"] for p in locked] == [project["version"]]
