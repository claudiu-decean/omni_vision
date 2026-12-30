"""Draw 3D boxes on camera images, to check calibration by eye."""

from __future__ import annotations

import torch
from PIL import Image, ImageDraw
from torch import Tensor
from torchvision.transforms.v2.functional import to_pil_image

from omni_vision.core.boxes import box_corners
from omni_vision.core.geometry import project

NEAR = 0.5  # meters; edges are cut here, because points behind the camera have no pixel
COLORS = (
    (255, 158, 0), (255, 99, 71), (255, 127, 80), (255, 140, 0), (233, 150, 70),
    (0, 0, 230), (255, 61, 99), (220, 20, 60), (47, 200, 79), (112, 128, 144),
)  # one per detection class  # fmt: skip
_EDGES = [(i, (i + 1) % 4) for i in range(4)]  # front face
_EDGES += [(a + 4, b + 4) for a, b in _EDGES] + [(i, i + 4) for i in range(4)]
_EDGES += [(0, 2), (1, 3)]  # a cross marks the front


def box_segments(box: Tensor, ego2img: Tensor) -> list[tuple[float, float, float, float]]:
    """The edges of one box in pixels, cut where they pass behind the camera."""
    corners = box_corners(box[None])[0]
    _, depth = project(corners, ego2img)
    lines = []
    for a, b in _EDGES:
        ends = corners[[a, b]]
        near = depth[[a, b]] < NEAR
        if near.all():
            continue
        if near.any():
            t = (NEAR - depth[a]) / (depth[b] - depth[a])
            ends[int(near.nonzero()[0])] = corners[a] + t * (corners[b] - corners[a])
        pixels, _ = project(ends, ego2img)
        x0, y0, x1, y1 = pixels.flatten().tolist()
        lines.append((x0, y0, x1, y1))
    return lines


def draw_boxes(image: Tensor, ego2img: Tensor, boxes: Tensor, labels: Tensor) -> Image.Image:
    """``image`` ``[3, H, W]`` in [0, 1] with the boxes that its camera sees."""
    out: Image.Image = to_pil_image(image.cpu())
    pen = ImageDraw.Draw(out)
    for box, label in zip(boxes, labels.tolist(), strict=True):
        for line in box_segments(box, ego2img):
            pen.line(line, fill=COLORS[label], width=2)
    return out


def camera_grid(images: list[Image.Image], columns: int = 3) -> Image.Image:
    w, h = images[0].size
    rows = -(-len(images) // columns)
    grid = Image.new("RGB", (columns * w, rows * h))
    for i, img in enumerate(images):
        grid.paste(img, (i % columns * w, i // columns * h))
    return grid


def draw_sample(sample: dict[str, Tensor], frame: int = -1) -> Image.Image:
    """All cameras of a multi-view sample. Boxes belong to the current frame, ``-1``.

    For a history frame, boxes are moved into its ego frame, so only parked objects line up.
    """
    boxes = sample["boxes_3d"].clone()
    frames = len(sample["image"])
    if frame % frames != frames - 1:
        motion = sample["ego_motion"][frame % frames]
        boxes[:, :3] = boxes[:, :3] @ motion[:3, :3].T + motion[:3, 3]
        boxes[:, 6] += torch.atan2(motion[1, 0], motion[0, 0])
    views = zip(sample["image"][frame], sample["ego2img"][frame], strict=True)
    return camera_grid([draw_boxes(i, m, boxes, sample["labels_3d"]) for i, m in views])
