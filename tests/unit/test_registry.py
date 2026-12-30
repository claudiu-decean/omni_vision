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
    with pytest.raises(UnknownComponentError, match=r"^unknown component group 'nope'"):
        registry.build("nope", {"name": "linear"}, path="x")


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


def test_build_error_names_config_path(registry: Registry) -> None:
    with pytest.raises(UnknownComponentError) as exc:
        registry.build("neck", {"name": "foo"}, path="model.neck")
    assert str(exc.value).startswith("model.neck.name: unknown neck component 'foo'")


@pytest.mark.parametrize("key", ["_target_", "_partial_", "_args_", "_recursive_", "_convert_"])
def test_build_rejects_nested_hydra_instantiate_keys(registry: Registry, key: str) -> None:
    with pytest.raises(ConfigError, match=r"model\.neck\.sub\.inner"):
        registry.build(
            "neck", {"name": "linear", "sub": {"inner": {key: "os.system"}}}, path="model.neck"
        )


@pytest.mark.parametrize("bad", ["siglip2_base", 3, ["name"]])
def test_build_rejects_non_mapping_config(registry: Registry, bad: object) -> None:
    with pytest.raises(ConfigError, match="mapping"):
        registry.build("neck", bad, path="teachers.dinov3")  # type: ignore[arg-type]


def test_build_converts_omegaconf_to_plain_containers() -> None:
    from omegaconf import OmegaConf

    reg = Registry()
    seen: dict[str, object] = {}

    @reg.register("loss", "probe")
    def probe(betas: object, inner: object) -> None:
        seen.update(betas=betas, inner=inner)

    reg.build("loss", OmegaConf.create({"name": "probe", "betas": [0.9, 0.99], "inner": {"a": 1}}))
    assert type(seen["betas"]) is list
    assert type(seen["inner"]) is dict


def test_build_refuses_name_in_extra(registry: Registry) -> None:
    with pytest.raises(ConfigError, match="name"):
        registry.build("neck", {"name": "linear"}, name="fpn")


def test_global_registry_loads_builtin_components_on_first_use() -> None:
    # Fresh interpreter: nothing but the registry is imported, yet built-ins resolve.
    import subprocess
    import sys

    code = (
        "from omni_vision.core import registry as r\n"
        "assert r.build('teacher', {'name': 'tiny_vit', 'embed_dim': 8}).embed_dim == 8\n"
        "for g, n in [('dataset', 'synthetic'), ('modality', 'timm_image'),\n"
        "             ('modality', 'dummy_lidar'), ('neck', 'fpn_lite'), ('fusion', 'sum'),\n"
        "             ('task', 'distill_feature'), ('loss', 'fixed'), ('loss', 'uncertainty')]:\n"
        "    assert n in r.available(g), (g, n)\n"
    )
    proc = subprocess.run(  # noqa: S603 - fixed argv
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, timeout=120
    )
    assert proc.returncode == 0, proc.stderr[-2000:]


def test_plain_registry_has_no_builtins() -> None:
    assert Registry().available("teacher") == []
