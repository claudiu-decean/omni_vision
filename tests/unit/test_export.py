import pytest

from omni_vision.cli.export import export
from omni_vision.config import compose
from omni_vision.core.errors import ConfigError


def test_coreml_on_non_darwin_raises(monkeypatch: pytest.MonkeyPatch) -> None:  # TC47
    monkeypatch.setattr("sys.platform", "linux")
    with pytest.raises(RuntimeError, match="macOS"):  # before the checkpoint is even read
        export(compose(["ckpt=missing.ckpt", "format=coreml"], config_name="export"))


@pytest.mark.parametrize("bad", ["format=tflite", "precision=int8"])
def test_unknown_export_option_lists_choices(bad: str) -> None:
    with pytest.raises(ConfigError, match="Use one of"):
        export(compose(["ckpt=missing.ckpt", bad], config_name="export"))
