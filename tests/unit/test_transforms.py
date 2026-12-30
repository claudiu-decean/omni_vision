import pytest
import torch
from PIL import Image

from omni_vision.data.transforms import build_transform


@pytest.mark.parametrize("augment", [True, False])
@pytest.mark.parametrize("size", [(1600, 900), (300, 900), (32, 18)])  # W, H
def test_transforms_output_448x256_in_unit_range(augment: bool, size: tuple[int, int]) -> None:
    out = build_transform([256, 448], augment=augment)(Image.effect_noise(size, 90).convert("RGB"))
    assert out.shape == (3, 256, 448)
    assert out.dtype == torch.float32
    assert out.min() >= 0
    assert out.max() <= 1


def test_eval_transform_is_a_deterministic_center_crop() -> None:
    img = Image.new("RGB", (448 + 200, 256))
    img.paste((255, 255, 255), (100, 0, 548, 256))  # white exactly where the crop lands
    t = build_transform([256, 448], augment=False)
    assert t(img).min() == 1.0


def test_train_transform_varies_and_follows_the_seed() -> None:
    img = Image.effect_noise((640, 360), 90).convert("RGB")
    t = build_transform([64, 128], augment=True)
    torch.manual_seed(0)
    a, b = t(img), t(img)
    torch.manual_seed(0)
    assert torch.equal(a, t(img))
    assert not torch.equal(a, b)
