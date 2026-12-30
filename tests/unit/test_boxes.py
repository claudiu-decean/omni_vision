import math

import pytest
import torch

from omni_vision.core.boxes import (
    DETECTION_CLASSES,
    box_corners,
    decode_boxes,
    detection_label,
    encode_boxes,
)

BOXES = torch.tensor(
    [
        [10.0, -5.0, 0.5, 1.9, 4.5, 1.6, 0.3, 2.0, -1.0],
        [-40.0, 30.0, -1.0, 0.6, 0.7, 1.8, -3.1, 0.0, 0.0],
    ]
)


def test_box_encode_decode_round_trip() -> None:  # TC28
    encoded = encode_boxes(BOXES)
    assert encoded.shape == (2, 10)
    torch.testing.assert_close(encoded[0, 6:8], torch.tensor([math.sin(0.3), math.cos(0.3)]))
    torch.testing.assert_close(decode_boxes(encoded), BOXES)
    layers = encoded.expand(6, 3, 2, 10)
    torch.testing.assert_close(decode_boxes(layers), BOXES.expand(6, 3, 2, 9))


def test_unknown_velocity_stays_unknown_and_leaves_the_rest() -> None:
    box = BOXES[:1].clone()
    box[0, 7:] = math.nan
    encoded = encode_boxes(box)
    assert encoded[0, 8:].isnan().all()
    assert encoded[0, :8].isfinite().all()


def test_no_boxes_keep_their_shape() -> None:
    empty = torch.zeros(0, 9)
    assert encode_boxes(empty).shape == (0, 10)
    assert decode_boxes(torch.zeros(0, 10)).shape == (0, 9)
    assert box_corners(empty).shape == (0, 8, 3)


def test_box_corners_put_length_along_the_heading() -> None:
    # width 2, length 4, height 1.5; heading +y
    corners = box_corners(torch.tensor([[1.0, 2.0, 3.0, 2.0, 4.0, 1.5, math.pi / 2, 0.0, 0.0]]))[0]
    torch.testing.assert_close(corners.amin(0), torch.tensor([0.0, 0.0, 2.25]))
    torch.testing.assert_close(corners.amax(0), torch.tensor([2.0, 4.0, 3.75]))
    front = corners[:4]  # the first four corners are the front face
    torch.testing.assert_close(front[:, 1], torch.full((4,), 4.0))


@pytest.mark.parametrize(
    ("category", "name"),
    [
        ("vehicle.car", "car"),
        ("vehicle.truck", "truck"),
        ("vehicle.bus.bendy", "bus"),
        ("vehicle.bus.rigid", "bus"),
        ("vehicle.trailer", "trailer"),
        ("vehicle.construction", "construction_vehicle"),
        ("human.pedestrian.adult", "pedestrian"),
        ("human.pedestrian.child", "pedestrian"),
        ("human.pedestrian.construction_worker", "pedestrian"),
        ("human.pedestrian.police_officer", "pedestrian"),
        ("vehicle.motorcycle", "motorcycle"),
        ("vehicle.bicycle", "bicycle"),
        ("movable_object.trafficcone", "traffic_cone"),
        ("movable_object.barrier", "barrier"),
        ("human.pedestrian.stroller", None),
        ("vehicle.emergency.police", None),
        ("animal", None),
    ],
)
def test_categories_map_to_the_ten_detection_classes(category: str, name: str | None) -> None:
    label = detection_label(category)
    assert (None if label is None else DETECTION_CLASSES[label]) == name


def test_class_order_is_the_devkit_order() -> None:
    names = "car truck bus trailer construction_vehicle pedestrian motorcycle bicycle"
    assert (*names.split(), "traffic_cone", "barrier") == DETECTION_CLASSES
