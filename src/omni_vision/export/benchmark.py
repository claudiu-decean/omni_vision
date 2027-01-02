"""CPU runtime benchmarking helpers for exported ONNX, CoreML, and PyTorch models."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from omni_vision.core.errors import ConfigError
from omni_vision.export import coreml
from omni_vision.export.wrapper import Array, ExportWrapper


@dataclass(frozen=True)
class LatencyStats:
    median_ms: float
    mean_ms: float
    std_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float
    fps: float


@dataclass(frozen=True)
class RuntimeResult:
    runtime: str  # "onnx" | "coreml" | "pytorch"
    provider: str  # e.g. "CPUExecutionProvider", "CPU_ONLY", "cpu"
    load_ms: float
    stats: LatencyStats
    size_mb: float | None
    threads: int | None
    path: str | None
    notes: str


@dataclass(frozen=True)
class BenchmarkResult:
    ckpt: str
    out_path: Path
    input_shapes: dict[str, list[int]]
    seen_cells_per_camera: int | None
    environment: dict[str, Any]
    results: list[RuntimeResult]


def summarize(times_ms: Sequence[float]) -> LatencyStats:
    """Compute latency summary statistics and throughput (FPS) from millisecond timings."""
    if not times_ms:
        raise ConfigError("times_ms must not be empty")
    arr = np.asarray(times_ms, dtype=np.float64)
    median_ms = float(np.median(arr))
    return LatencyStats(
        median_ms=median_ms,
        mean_ms=float(np.mean(arr)),
        std_ms=float(np.std(arr)),
        p95_ms=float(np.percentile(arr, 95)),
        min_ms=float(np.min(arr)),
        max_ms=float(np.max(arr)),
        fps=1000.0 / median_ms if median_ms > 0.0 else 0.0,
    )


def _check_finite(outputs: Sequence[Array], label: str) -> None:
    for index, arr in enumerate(outputs):
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"{label} produced non-finite output at index {index}")


def measure(
    fn: Callable[[], Sequence[Array]],
    *,
    warmup: int,
    runs: int,
    label: str = "runtime",
) -> LatencyStats:
    """Run ``warmup`` untimed calls, then ``runs`` timed calls using ``perf_counter``."""
    if warmup < 0:
        raise ConfigError(f"warmup must be >= 0, got {warmup}")
    if runs < 1:
        raise ConfigError(f"runs must be >= 1, got {runs}")

    checked = False
    for _ in range(warmup):
        outputs = fn()
        if not checked:
            _check_finite(outputs, label)
            checked = True

    times_ms: list[float] = []
    for _ in range(runs):
        start = time.perf_counter()
        outputs = fn()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if not checked:
            _check_finite(outputs, label)
            checked = True
        times_ms.append(elapsed_ms)
    return summarize(times_ms)


def artifact_size_mb(path: Path) -> float:
    """Return size in MiB for a file (``.onnx``) or directory (``.mlpackage``)."""
    if path.is_file():
        return path.stat().st_size / (1024 * 1024)
    total = sum(entry.stat().st_size for entry in path.rglob("*") if entry.is_file())
    return total / (1024 * 1024)


def onnx_feeds(inputs: Mapping[str, Tensor], input_names: Sequence[str]) -> dict[str, Array]:
    """Pre-allocate contiguous NumPy feeds for ONNX Runtime."""
    return {n: np.ascontiguousarray(inputs[n].detach().cpu().numpy()) for n in input_names}


def coreml_feeds(inputs: Mapping[str, Tensor], input_names: Sequence[str]) -> dict[str, Array]:
    """Pre-allocate contiguous NumPy feeds matching CoreML input dtypes."""
    return {
        n: np.ascontiguousarray(
            inputs[n].detach().cpu().numpy(),
            dtype=np.float32 if inputs[n].is_floating_point() else np.int32,
        )
        for n in input_names
    }


def _append_note(note: str, extra: str) -> str:
    return f"{note}; {extra}" if note else extra


def benchmark_onnx(
    path: Path,
    feeds: Mapping[str, Array],
    output_names: Sequence[str],
    *,
    warmup: int,
    runs: int,
    threads: int | None,
    note: str = "",
) -> RuntimeResult:
    """Benchmark an ONNX model on CPU with ``CPUExecutionProvider``."""
    import onnxruntime as ort  # optional extra `export`

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads is not None:
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1

    start = time.perf_counter()
    session = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - start) * 1000.0

    names = list(output_names)
    feed_dict = dict(feeds)
    stats = measure(
        lambda: session.run(names, feed_dict),
        warmup=warmup,
        runs=runs,
        label="onnx",
    )
    return RuntimeResult(
        runtime="onnx",
        provider="CPUExecutionProvider",
        load_ms=load_ms,
        stats=stats,
        size_mb=artifact_size_mb(path),
        threads=threads,
        path=str(path),
        notes=note,
    )


def benchmark_coreml(
    path: Path,
    feeds: Mapping[str, Array],
    output_names: Sequence[str],
    *,
    warmup: int,
    runs: int,
    threads: int | None,
    note: str = "",
) -> RuntimeResult:
    """Benchmark a CoreML ``.mlpackage`` on ``ComputeUnit.CPU_ONLY`` (macOS only)."""
    if sys.platform != "darwin":
        raise RuntimeError("CoreML benchmark needs macOS; remove coreml from runtimes")

    start = time.perf_counter()
    model = coreml.load(path, "CPU_ONLY")
    load_ms = (time.perf_counter() - start) * 1000.0

    keys = [coreml.output_name(n) for n in output_names]
    feed_dict = dict(feeds)

    def _run() -> list[Array]:
        raw = model.predict(feed_dict)
        return [raw[k] for k in keys]

    notes = _append_note(note, "threads setting ignored by CoreML") if threads is not None else note
    stats = measure(_run, warmup=warmup, runs=runs, label="coreml")
    return RuntimeResult(
        runtime="coreml",
        provider="CPU_ONLY",
        load_ms=load_ms,
        stats=stats,
        size_mb=artifact_size_mb(path),
        threads=None,
        path=str(path),
        notes=notes,
    )


def benchmark_pytorch(
    wrapper: ExportWrapper,
    inputs: Sequence[Tensor],
    *,
    warmup: int,
    runs: int,
    threads: int | None,
    note: str = "",
) -> RuntimeResult:
    """Benchmark ``ExportWrapper`` eagerly on CPU under ``torch.inference_mode``."""
    prev_threads = torch.get_num_threads()
    cpu_inputs = tuple(x.detach().cpu().contiguous() for x in inputs)
    if threads is not None:
        torch.set_num_threads(threads)
    try:
        with torch.inference_mode():
            stats = measure(
                lambda: [o.numpy() for o in wrapper(*cpu_inputs)],
                warmup=warmup,
                runs=runs,
                label="pytorch",
            )
    finally:
        if threads is not None:
            torch.set_num_threads(prev_threads)

    return RuntimeResult(
        runtime="pytorch",
        provider="cpu",
        load_ms=0.0,
        stats=stats,
        size_mb=None,
        threads=threads if threads is not None else prev_threads,
        path=None,
        notes=note,
    )


def format_table(results: Sequence[RuntimeResult]) -> str:
    """Format benchmark results as an aligned plain-text table."""
    header = (
        f"{'Runtime':<8} {'Provider':<21} {'Threads':>7} {'Size MB':>8} "
        f"{'Load ms':>9} {'Median ms':>10} {'p95 ms':>9} {'FPS':>7}  Notes"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for item in results:
        threads_text = str(item.threads) if item.threads is not None else "default"
        size_text = f"{item.size_mb:.1f}" if item.size_mb is not None else "-"
        lines.append(
            f"{item.runtime:<8} {item.provider:<21} {threads_text:>7} {size_text:>8} "
            f"{item.load_ms:>9.1f} {item.stats.median_ms:>10.1f} {item.stats.p95_ms:>9.1f} "
            f"{item.stats.fps:>7.2f}  {item.notes}"
        )
    return "\n".join(lines)


def write_report(result: BenchmarkResult, path: Path) -> Path:
    """Write ``result`` to ``path`` as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(result)
    payload["out_path"] = str(result.out_path)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
