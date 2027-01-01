"""The camera lookup that ONNX can convert equals the stable sort before it (ADR-0007).

``earlier_find`` is a copy of that code. Outputs are compared bit for bit.
"""

import pytest
import torch
from torch import Tensor

from omni_vision.components import build
from omni_vision.core.geometry import focal_length, project, rigid_transform
from omni_vision.core.types import ViewGeometry
from omni_vision.models.bev.bevformer import SeenQueries
from omni_vision.models.bev.sampling import cell_centers, is_seen

RANGE = (-20.0, -12.0, -2.0, 20.0, 12.0, 4.0)
SIZE = (64, 128)


def _views(rig: str) -> ViewGeometry:
    """Two samples with three cameras each; the cars are turned differently."""
    ego2img = build("dataset", {"name": "synthetic_multiview", "image_size": SIZE}).ego2img
    turn = torch.stack([torch.eye(4), rigid_transform([0.9, 0, 0, 0.436], [1, 2, 0]).float()])
    ego2img = ego2img @ turn[:, None]
    if rig == "one camera sees nothing":
        ego2img[0, 1, 2, 3] = -1000
    if rig == "no camera sees anything":
        ego2img[..., 2, 3] = -1000
    return ViewGeometry(ego2img, focal_length(ego2img), SIZE)


RIGS = ["all cameras see cells", "one camera sees nothing", "no camera sees anything"]


def earlier_find(points: Tensor, views: ViewGeometry) -> list[Tensor]:
    heights = points.shape[2]
    pixels, depth = project(points.flatten(0, 2), views.ego2img)
    seen = is_seen(pixels, depth, views.image_size)
    b, n = seen.shape[:2]
    pixels, seen = pixels.view(b * n, -1, heights, 2), seen.view(b * n, -1, heights)
    hit = seen.any(-1)
    length = max(1, int(hit.sum(1).max()))
    index = hit.int().argsort(dim=1, descending=True, stable=True)[:, :length]
    rows = torch.arange(b * n, device=index.device)[:, None]
    return [index, pixels[rows, index], seen[rows, index]]


def _check_lookup(rig: str, device: str) -> None:
    views = _views(rig)
    views = ViewGeometry(views.ego2img.to(device), views.focal.to(device), SIZE)
    points = cell_centers((24, 40), RANGE, 4).to(device)
    found = SeenQueries.find(points, views)
    for new, old in zip(
        [found.index, found.pixels, found.seen], earlier_find(points, views), strict=True
    ):
        assert new.dtype == old.dtype
        assert torch.equal(new, old)


@pytest.mark.parametrize("rig", RIGS)
def test_lookup_equals_the_stable_sort(rig: str) -> None:  # TC1
    _check_lookup(rig, "cpu")


@pytest.mark.mps
@pytest.mark.parametrize("rig", RIGS)
def test_lookup_equals_the_stable_sort_on_mps(rig: str) -> None:  # TC2
    _check_lookup(rig, "mps")
