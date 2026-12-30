import pytest

from omni_vision.components import build
from omni_vision.config import compose
from omni_vision.data.datamodule import OmniDataModule


def test_waymo_stub_not_implemented_points_to_adapter() -> None:  # TC35
    with pytest.raises(NotImplementedError, match=r"omni_vision\.data\.base\.DatasetAdapter"):
        OmniDataModule(compose(["data=waymo"]).data).setup()
    with pytest.raises(NotImplementedError):
        build("dataset", {"name": "waymo"})
