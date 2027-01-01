"""Draw detections and labeled boxes from above."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from PIL import Image, ImageDraw
from torch import Tensor

from omni_vision.core.boxes import box_corners
from omni_vision.utils.draw import COLORS

PIXELS_PER_METER = 10
TRUTH = (0, 0, 0)
CAR = (200, 200, 200)
BACKGROUND = (245, 245, 245)


def draw_bev(
    found: Mapping[str, Tensor], truth: Mapping[str, Tensor], pc_range: Sequence[float]
) -> Image.Image:
    """Labeled boxes in black and detections in the color of their class. Ahead is up.

    A line from the center to the front shows the heading. The gray box is the own car.
    """
    x0, y0, _, x1, y1, _ = pc_range
    size = (round((y1 - y0) * PIXELS_PER_METER), round((x1 - x0) * PIXELS_PER_METER))
    image = Image.new("RGB", size, BACKGROUND)
    pen = ImageDraw.Draw(image)

    def pixel(x: float, y: float) -> tuple[float, float]:
        return (y1 - y) * PIXELS_PER_METER, (x1 - x) * PIXELS_PER_METER

    # The origin of the ego frame is the rear axle.
    pen.rectangle([*pixel(3.8, 0.9), *pixel(-1.0, -0.9)], fill=CAR)
    for boxes, labels, width in (
        (truth["boxes"], None, 3),
        (found["boxes"], found["labels"].tolist(), 1),
    ):
        flat = boxes.cpu()
        corners = box_corners(flat)
        for i, box in enumerate(flat):
            color = TRUTH if labels is None else COLORS[labels[i]]
            # Of each face: the two upper corners.
            outline = [pixel(*corners[i, c, :2].tolist()) for c in (0, 1, 5, 4)]
            pen.line([*outline, outline[0]], fill=color, width=width)
            front = (corners[i, 0, :2] + corners[i, 1, :2]) / 2
            pen.line([pixel(*box[:2].tolist()), pixel(*front.tolist())], fill=color, width=width)
    return image
