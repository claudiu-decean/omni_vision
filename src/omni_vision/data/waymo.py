"""``waymo``: placeholder for the Waymo Open Dataset (ADR-0003)."""

from __future__ import annotations

from typing import Any

from omni_vision.core.registry import register


@register("dataset", "waymo")
class WaymoDataset:
    def __init__(self, **_: Any) -> None:
        raise NotImplementedError(
            "the Waymo dataset is not implemented yet. To add it, subclass "
            "omni_vision.data.base.DatasetAdapter; omni_vision.data.nuscenes is an example."
        )
