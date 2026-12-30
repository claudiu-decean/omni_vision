from dataclasses import dataclass

import pytest

from omni_vision.core.errors import ConfigError, UnknownComponentError
from omni_vision.core.registry import Registry


@pytest.fixture
def registry() -> Registry:
    reg = Registry()

    @reg.register("neck", "linear")
    @dataclass
    class Linear:
        dim: int = 8

    @reg.register("neck", "fpn")
    @dataclass
    class Fpn:
        dim: int = 8

    return reg


def test_build_unknown_name_lists_available(registry: Registry) -> None:
    with pytest.raises(UnknownComponentError) as exc:
        registry.build("neck", {"name": "foo"})
    msg = str(exc.value)
    assert "neck" in msg
    assert "'foo'" in msg
    assert "fpn, linear" in msg  # sorted alternatives


def test_build_unknown_group_raises(registry: Registry) -> None:
    with pytest.raises(UnknownComponentError, match="group 'nope'"):
        registry.build("nope", {"name": "linear"})


def test_register_duplicate_name_raises(registry: Registry) -> None:
    with pytest.raises(ValueError, match="already registered"):

        @registry.register("neck", "linear")
        class Other:
            pass


def test_build_passes_kwargs_and_extra(registry: Registry) -> None:
    obj = registry.build("neck", {"name": "linear", "dim": 4})
    assert obj.dim == 4
    obj2 = registry.build("neck", {"name": "linear"}, dim=16)
    assert obj2.dim == 16


@pytest.mark.parametrize("key", ["_target_", "_partial_"])
def test_build_rejects_hydra_instantiate_keys(registry: Registry, key: str) -> None:
    with pytest.raises(ConfigError, match=key):
        registry.build("neck", {"name": "linear", key: "os.system"})


def test_build_requires_name(registry: Registry) -> None:
    with pytest.raises(ConfigError, match="name"):
        registry.build("neck", {"dim": 3})


def test_available_lists_sorted_names(registry: Registry) -> None:
    assert registry.available("neck") == ["fpn", "linear"]
    assert registry.available("head") == []
