"""Integration tests for ``omni_vision.cli.benchmark`` (spec 98)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

from omni_vision.cli.benchmark import benchmark
from omni_vision.cli.export import export
from omni_vision.config import compose
from tests.integration.test_export_detector import _checkpoint

pytestmark = pytest.mark.integration


def test_benchmark_detector_onnx_and_pytorch_cpu(tmp_path: Path) -> None:  # TC8
    ckpt = _checkpoint(tmp_path / "detector.ckpt", "bevformer_v2", "[-1]")
    out = tmp_path / "bench"
    cfg = compose(
        [
            f"ckpt='{ckpt}'",
            "runtimes=[onnx,pytorch]",
            "warmup=1",
            "runs=2",
            f"out_dir='{out}'",
        ],
        config_name="benchmark",
    )
    result = benchmark(cfg)
    assert result.out_path == out / "benchmark.json"
    assert result.out_path.is_file()
    assert result.seen_cells_per_camera is not None
    assert result.seen_cells_per_camera > 0
    by_name = {item.runtime: item for item in result.results}
    assert set(by_name) == {"onnx", "pytorch"}
    assert by_name["onnx"].provider == "CPUExecutionProvider"
    assert by_name["onnx"].load_ms >= 0.0
    assert by_name["onnx"].size_mb is not None
    assert by_name["onnx"].size_mb > 0.0
    assert by_name["onnx"].stats.median_ms > 0.0
    assert by_name["onnx"].stats.fps > 0.0
    assert "static_shapes=False" in by_name["onnx"].notes
    assert by_name["pytorch"].size_mb is None
    assert by_name["pytorch"].stats.median_ms > 0.0

    payload = json.loads(result.out_path.read_text(encoding="utf-8"))
    assert payload["seen_cells_per_camera"] == result.seen_cells_per_camera
    assert "load_avg" in payload["environment"]


@pytest.mark.skipif(sys.platform != "darwin", reason="CoreML needs macOS")
@pytest.mark.filterwarnings("ignore")  # coremltools emits its own deprecation warnings
def test_benchmark_detector_coreml_cpu_only(tmp_path: Path) -> None:  # TC9
    ckpt = _checkpoint(tmp_path / "detector.ckpt", "bevformer_v2", "[-1]")
    out = tmp_path / "bench"
    cfg = compose(
        [
            f"ckpt='{ckpt}'",
            "runtimes=[coreml]",
            "warmup=1",
            "runs=2",
            f"out_dir='{out}'",
        ],
        config_name="benchmark",
    )
    result = benchmark(cfg)
    assert len(result.results) == 1
    item = result.results[0]
    assert item.runtime == "coreml"
    assert item.provider == "CPU_ONLY"
    assert item.load_ms >= 0.0
    assert item.size_mb is not None
    assert item.size_mb > 0.0
    assert item.stats.median_ms > 0.0
    assert "static_shapes=True" in item.notes


def test_benchmark_student_reuses_exported_onnx(
    tiny_ckpt: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # TC10
    exported = export(
        compose([f"ckpt='{tiny_ckpt}'", f"out_dir='{tmp_path}'"], config_name="export")
    )

    def _fail_export(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("export_onnx should not be called when onnx_path is set")

    monkeypatch.setattr("omni_vision.cli.benchmark.export_onnx", _fail_export)
    out = tmp_path / "bench"
    cfg = compose(
        [
            f"ckpt='{tiny_ckpt}'",
            "runtimes=[onnx]",
            "warmup=1",
            "runs=2",
            f"onnx_path='{exported.path}'",
            f"out_dir='{out}'",
        ],
        config_name="benchmark",
    )
    result = benchmark(cfg)
    assert result.seen_cells_per_camera is None
    assert result.results[0].path == str(exported.path)
    assert result.results[0].stats.median_ms > 0.0


def test_benchmark_threads_override_restores_torch_threads(tmp_path: Path) -> None:  # TC11
    ckpt = _checkpoint(tmp_path / "detector.ckpt", "ipm", "[]")
    before = torch.get_num_threads()
    cfg = compose(
        [
            f"ckpt='{ckpt}'",
            "runtimes=[pytorch]",
            "warmup=0",
            "runs=1",
            "threads=1",
            f"out_dir='{tmp_path / 'bench'}'",
        ],
        config_name="benchmark",
    )
    result = benchmark(cfg)
    assert result.results[0].threads == 1
    assert torch.get_num_threads() == before
