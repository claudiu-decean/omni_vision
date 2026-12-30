from typing import Any

import pytest
import torch
from PIL import Image

from omni_vision.components import build
from omni_vision.core.errors import ConfigError
from omni_vision.core.geometry import project
from omni_vision.data.datamodule import collate
from omni_vision.utils.draw import COLORS, draw_boxes, draw_sample

BLACK = torch.zeros(3, 64, 128)


def _ds(split: str = "train", **kw: Any) -> Any:
    return build("dataset", {"name": "synthetic_multiview", **kw}, split=split, seed=0)


def test_samples_have_the_multiview_format_and_repeat() -> None:
    ds = _ds()
    batch = collate([ds[1], ds[2]])
    assert batch["image"].shape == (2, 2, 3, 3, 64, 128)
    assert batch["ego2img"].shape == (2, 2, 3, 4, 4)
    assert batch["ego_motion"].shape == (2, 1, 4, 4)
    assert len(batch["boxes_3d"]) == 2
    torch.testing.assert_close(ds[1]["image"], batch["image"][0])
    assert not torch.equal(ds[1]["image"], _ds("val")[1]["image"])


def test_building_and_reading_leaves_the_global_random_state_alone() -> None:
    before = torch.get_rng_state()
    _ds()[0]
    assert torch.equal(torch.get_rng_state(), before)


def test_every_box_is_seen_at_its_projected_position() -> None:
    ds = _ds(max_boxes=1, history=[])
    for sample in (ds[i] for i in range(16)):
        pixels, depth = project(sample["boxes_3d"][:, :3], sample["ego2img"][0])
        size = torch.tensor([128, 64])
        seen = (depth[:, 0] > 0) & ((pixels[:, 0] >= 0) & (pixels[:, 0] < size - 1)).all(-1)
        assert seen.any()
        color = ds.colors[sample["labels_3d"][0]]
        for view in seen.nonzero().flatten():
            u, v = pixels[view, 0].round().long()
            patch = sample["image"][0, view, :, v, u]
            torch.testing.assert_close(patch / patch.norm(), color / color.norm())


def test_history_shows_where_things_were() -> None:
    sample = _ds(max_boxes=1)[1]
    motion, box = sample["ego_motion"][0], sample["boxes_3d"][0]
    before = motion[:3, :3] @ box[:3] + motion[:3, 3]
    before[:2] -= 0.5 * box[7:]
    assert float(motion[0, 3]) == 2.0  # 0.5 s at 4 m/s
    pixels, depth = project(before[None], sample["ego2img"][0])
    view = int(depth[:, 0].argmax())
    u, v = pixels[view, 0].round().long()
    assert sample["image"][0, view, :, v, u].max() > 0.1  # brighter than the background noise


def test_scene_start_has_no_history() -> None:
    ds = _ds()
    assert [ds[i]["history_valid"].tolist() for i in (0, 1, 4)] == [[False], [True], [False]]
    torch.testing.assert_close(ds[4]["ego_motion"][0], torch.eye(4))


@pytest.mark.parametrize("bad", [{"cameras": 2}, {"history": [0]}, {"num_classes": 11}])
def test_bad_settings_are_rejected(bad: dict[str, Any]) -> None:
    with pytest.raises(ConfigError, match=f"data.{next(iter(bad))}"):
        _ds(**bad)


def _drawn(image: Image.Image, label: int) -> torch.Tensor:
    pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    return (pixels.view(image.height, image.width, 3) == torch.tensor(COLORS[label])).all(-1)


def test_draw_boxes_outlines_the_box_in_front_of_the_camera() -> None:
    ego2img = _ds().ego2img[0]
    box = torch.tensor([[10.0, 0.0, 1.5, 2.0, 4.0, 1.5, 0.0, 0.0, 0.0]])
    drawn = _drawn(draw_boxes(BLACK, ego2img, box, torch.tensor([5])), 5)
    rows, columns = drawn.any(1).nonzero().flatten(), drawn.any(0).nonzero().flatten()
    near, _ = project(torch.tensor([[8.0, 1.0, 2.25], [8.0, -1.0, 0.75]]), ego2img)
    found = torch.stack([columns[[0, -1]], rows[[0, -1]]], dim=1).float()
    torch.testing.assert_close(found, near, atol=2, rtol=0)
    behind = box * torch.tensor([-1.0, *[1.0] * 8])
    assert not _drawn(draw_boxes(BLACK, ego2img, behind, torch.tensor([5])), 5).any()


def test_draw_boxes_cuts_a_box_that_passes_the_camera() -> None:
    ego2img = _ds().ego2img[0]
    box = torch.tensor([[1.0, 1.5, 1.0, 2.0, 8.0, 1.5, 0.0, 0.0, 0.0]])  # from x = -3 to 5
    drawn = _drawn(draw_boxes(BLACK, ego2img, box, torch.tensor([0])), 0)
    assert drawn[:, :64].any()  # it is on the left
    assert not drawn[:, 64:].any()


def test_draw_sample_moves_boxes_into_the_history_frame() -> None:
    sample = _ds(cameras=4)[1]
    grid = draw_sample(sample, 0)
    assert grid.size == (3 * 128, 2 * 64)
    unmoved = {**sample, "ego_motion": torch.eye(4)[None]}
    assert grid.tobytes() != draw_sample(unmoved, 0).tobytes()
    assert draw_sample(sample).tobytes() == draw_sample(unmoved).tobytes()  # the current frame
