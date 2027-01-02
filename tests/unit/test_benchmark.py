"""Unit tests for ``omni_vision.export.benchmark`` (spec 98)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from omni_vision.cli.benchmark import benchmark
from omni_vision.config import compose
from omni_vision.core.errors import ConfigError
from omni_vision.export.benchmark import (
    BenchmarkResult,
    LatencyStats,
    RuntimeResult,
    format_table,
    measure,
    summarize,
    write_report,
)


def test_summarize_computes_percentiles_and_fps() -> None:  # TC1
    stats = summarize([10.0, 20.0, 30.0, 40.0, 50.0])
    assert stats.median_ms == pytest.approx(30.0)
    assert stats.mean_ms == pytest.approx(30.0)
    assert stats.std_ms == pytest.approx(math.sqrt(200.0))
    assert stats.p95_ms == pytest.approx(48.0)
    assert stats.min_ms == pytest.approx(10.0)
    assert stats.max_ms == pytest.approx(50.0)
    assert stats.fps == pytest.approx(1000.0 / 30.0)

    with pytest.raises(ConfigError, match="empty"):
        summarize([])


def test_measure_runs_warmup_then_timed_runs() -> None:  # TC2
    calls: list[int] = []

    def fn() -> list[np.ndarray]:
        calls.append(len(calls))
        return [np.array([1.0, 2.0], dtype=np.float32)]

    stats = measure(fn, warmup=2, runs=5, label="dummy")
    assert len(calls) == 7
    assert stats.median_ms >= 0.0
    assert stats.fps > 0.0

    with pytest.raises(ConfigError, match="warmup"):
        measure(fn, warmup=-1, runs=1)
    with pytest.raises(ConfigError, match="runs"):
        measure(fn, warmup=0, runs=0)


def test_format_table_and_json_report_schema(tmp_path: Path) -> None:  # TC5
    stats = LatencyStats(
        median_ms=100.0,
        mean_ms=101.0,
        std_ms=2.0,
        p95_ms=105.0,
        min_ms=98.0,
        max_ms=106.0,
        fps=10.0,
    )
    results = [
        RuntimeResult(
            runtime="onnx",
            provider="CPUExecutionProvider",
            load_ms=250.0,
            stats=stats,
            size_mb=12.5,
            threads=4,
            path="model.onnx",
            notes="static_shapes=False",
        )
    ]
    table = format_table(results)
    for token in ("onnx", "CPUExecutionProvider", "250.0", "100.0", "105.0", "10.00", "12.5"):
        assert token in table

    out = tmp_path / "sub" / "benchmark.json"
    report = BenchmarkResult(
        ckpt="best.ckpt",
        out_path=out,
        input_shapes={"image": [2, 6, 3, 448, 800]},
        seen_cells_per_camera=626,
        environment={"os": "macOS", "cpu": "Apple M6"},
        results=results,
    )
    written = write_report(report, out)
    assert written == out
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["ckpt"] == "best.ckpt"
    assert payload["out_path"] == str(out)
    assert payload["input_shapes"] == {"image": [2, 6, 3, 448, 800]}
    assert payload["seen_cells_per_camera"] == 626
    assert payload["environment"] == {"os": "macOS", "cpu": "Apple M6"}
    assert len(payload["results"]) == 1
    assert payload["results"][0]["stats"]["median_ms"] == 100.0


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_output_raises(bad_value: float) -> None:  # TC7
    def fn() -> list[np.ndarray]:
        return [np.array([0.0, bad_value], dtype=np.float32)]

    with pytest.raises(RuntimeError, match=r"test-rt.*non-finite"):
        measure(fn, warmup=1, runs=1, label="test-rt")

    # Also checked on the first timed run when warmup == 0.
    with pytest.raises(RuntimeError, match=r"test-rt.*non-finite"):
        measure(fn, warmup=0, runs=1, label="test-rt")


@pytest.mark.parametrize(
    "override",
    [
        "runtimes=[tflite]",
        "runtimes=[]",
        "device=mps",
        "precision=int8",
        "warmup=-1",
        "runs=0",
        "threads=0",
    ],
)
def test_config_validation_rejects_invalid_options(override: str) -> None:  # TC3
    with pytest.raises(ConfigError):
        benchmark(compose(["ckpt=missing.ckpt", override], config_name="benchmark"))


def test_detector_fp16_coreml_rejected(monkeypatch: pytest.MonkeyPatch) -> None:  # TC3
    from types import SimpleNamespace

    monkeypatch.setattr("sys.platform", "darwin")
    monkeypatch.setattr(
        "omni_vision.cli.benchmark.load_student",
        lambda _p: SimpleNamespace(model=SimpleNamespace(bev_encoder=object()), cfg={"data": {}}),
    )
    with pytest.raises(ConfigError, match="fp32"):
        benchmark(
            compose(
                ["ckpt=dummy.ckpt", "runtimes=[coreml]", "precision=fp16"],
                config_name="benchmark",
            )
        )


@pytest.mark.parametrize("kind", ["missing_onnx", "dir_onnx", "missing_coreml", "file_coreml"])
def test_invalid_artifact_paths_fail_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:  # TC3
    monkeypatch.setattr("sys.platform", "darwin")
    monkeypatch.setattr(
        "omni_vision.cli.benchmark.load_student",
        lambda _p: (_ for _ in ()).throw(AssertionError("load_student should not be called")),
    )
    if kind == "missing_onnx":
        overrides = ["runtimes=[onnx]", f"onnx_path='{tmp_path / 'nope.onnx'}'"]
    elif kind == "dir_onnx":
        d = tmp_path / "dir.onnx"
        d.mkdir()
        overrides = ["runtimes=[onnx]", f"onnx_path='{d}'"]
    elif kind == "missing_coreml":
        overrides = ["runtimes=[coreml]", f"coreml_path='{tmp_path / 'nope.mlpackage'}'"]
    else:
        f = tmp_path / "wrong.onnx"
        f.write_bytes(b"x")
        overrides = ["runtimes=[coreml]", f"coreml_path='{f}'"]
    with pytest.raises(ConfigError):
        benchmark(compose(["ckpt=dummy.ckpt", *overrides], config_name="benchmark"))


def test_coreml_rejected_on_non_macos(monkeypatch: pytest.MonkeyPatch) -> None:  # TC4
    monkeypatch.setattr("sys.platform", "linux")
    with pytest.raises(RuntimeError, match="macOS"):
        benchmark(compose(["ckpt=missing.ckpt", "runtimes=[coreml]"], config_name="benchmark"))


def test_reuses_existing_paths_without_reexporting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # TC6
    from types import SimpleNamespace

    from omni_vision.export.benchmark import LatencyStats, RuntimeResult

    fake_onnx = tmp_path / "model.onnx"
    fake_onnx.write_bytes(b"onnx")
    fake_ml = tmp_path / "model.mlpackage"
    fake_ml.mkdir()

    def _fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("export should not be called when artifact path is provided")

    fake_stats = LatencyStats(1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1000.0)
    calls: list[tuple[str, Path]] = []

    def _fake_bench(name: str) -> object:
        def _inner(path: Path, *_args: object, **_kwargs: object) -> RuntimeResult:
            calls.append((name, path))
            return RuntimeResult(name, "CPU", 1.0, fake_stats, 0.1, None, str(path), "")

        return _inner

    class _FakeWrapper:
        input_names = ("image",)
        output_names = ("out",)

        def __init__(self, _model: object) -> None:
            pass

        def eval(self) -> _FakeWrapper:
            return self

        def __call__(self, *_args: object) -> tuple[()]:
            return ()

    monkeypatch.setattr("sys.platform", "darwin")
    monkeypatch.setattr("omni_vision.cli.benchmark.export_onnx", _fail)
    monkeypatch.setattr("omni_vision.cli.benchmark.export_coreml", _fail)
    monkeypatch.setattr("omni_vision.cli.benchmark.benchmark_onnx", _fake_bench("onnx"))
    monkeypatch.setattr("omni_vision.cli.benchmark.benchmark_coreml", _fake_bench("coreml"))
    monkeypatch.setattr("omni_vision.cli.benchmark.ExportWrapper", _FakeWrapper)
    monkeypatch.setattr(
        "omni_vision.cli.benchmark.load_student",
        lambda _p: SimpleNamespace(model=SimpleNamespace(bev_encoder=None), cfg={"data": {}}),
    )
    import torch

    monkeypatch.setattr(
        "omni_vision.cli.benchmark.example_inputs",
        lambda _s, _seed: {"image": torch.zeros(1, 3, 8, 8)},
    )
    cfg = compose(
        [
            "ckpt=dummy.ckpt",
            "runtimes=[onnx,coreml]",
            f"onnx_path='{fake_onnx}'",
            f"coreml_path='{fake_ml}'",
            f"out_dir='{tmp_path / 'out'}'",
        ],
        config_name="benchmark",
    )
    result = benchmark(cfg)
    assert calls == [("onnx", fake_onnx), ("coreml", fake_ml)]
    assert [r.runtime for r in result.results] == ["onnx", "coreml"]
