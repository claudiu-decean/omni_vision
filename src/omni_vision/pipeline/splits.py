"""Find validation data that an earlier stage may have trained on."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from omni_vision.core.errors import ConfigError
from omni_vision.core.registry import REGISTRY
from omni_vision.data.nuscenes import official_scenes

log = logging.getLogger("omni_vision.pipeline")


def leaks(source: Mapping[str, Any], target: Mapping[str, Any]) -> list[str]:
    """What ``source`` trains on and ``target`` validates on; both are training configs.

    An image folder inside another one is not recognized as the same data.
    """
    theirs, mine = _settings(source), _settings(target)
    if "val_split" in theirs and "val_split" in mine:
        return _nuscenes(theirs, mine)
    if "val_fraction" in theirs and "val_fraction" in mine:
        if Path(theirs["root"]).resolve() != Path(mine["root"]).resolve():
            if not Path(theirs["root"]).is_dir():
                log.warning(
                    "the image folder %s no longer exists. If it was moved, check that no image of "
                    "its train split is in the val split of %s",
                    theirs["root"],
                    mine["root"],
                )
            return []
        same = all(theirs[k] == mine[k] for k in ("val_fraction", "seed"))
        return [] if same else ["other data.val_fraction or seed for the same folder"]
    return []


def _settings(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The dataset's settings, with its own defaults for those that the config leaves out."""
    dataset = REGISTRY.get("dataset", cfg["data"]["name"], path="data")
    parameters = inspect.signature(dataset).parameters.values()
    defaults = {p.name: p.default for p in parameters if p.default is not p.empty}
    return {**defaults, **cfg["data"], "seed": cfg["seed"]}


def _nuscenes(theirs: Mapping[str, Any], mine: Mapping[str, Any]) -> list[str]:
    keys = ["version", "val_split"] + ["val_scenes"] * (mine["val_split"] == "last")
    if all(theirs[k] == mine[k] for k in keys):
        return []
    try:
        return sorted(_scenes(theirs)["train"] & _scenes(mine)["val"])
    except ConfigError:  # not an official version, so its scenes are not known here
        return ["other data.val_split settings"]


def _scenes(settings: Mapping[str, Any]) -> dict[str, set[str]]:
    official = official_scenes(settings["version"])
    if settings["val_split"] == "official":
        return official
    names = sorted(official["train"] | official["val"])
    cut = len(names) - int(settings["val_scenes"])
    return {"train": set(names[:cut]), "val": set(names[cut:])}
