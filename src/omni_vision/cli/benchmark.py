"""Benchmark exported runtimes on CPU: ``python -m omni_vision.cli.benchmark ckpt=<path>``."""

from __future__ import annotations

import importlib.metadata
import logging
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import hydra
import torch
from omegaconf import DictConfig, ListConfig

from omni_vision.config import CONFIG_DIR
from omni_vision.core.errors import ConfigError
from omni_vision.core.geometry import focal_length
from omni_vision.core.types import EGO2IMG, ViewGeometry
from omni_vision.export.benchmark import (
    BenchmarkResult,
    RuntimeResult,
    benchmark_coreml,
    benchmark_onnx,
    benchmark_pytorch,
    coreml_feeds,
    format_table,
    onnx_feeds,
    write_report,
)
from omni_vision.export.coreml import export_coreml
from omni_vision.export.onnx import export_onnx
from omni_vision.export.wrapper import ExportWrapper, example_inputs
from omni_vision.models.bev.bevformer import BevFormerEncoder, SeenQueries
from omni_vision.training.checkpoint import LoadedStudent, load_student

log = logging.getLogger("omni_vision.benchmark")

ALLOWED_RUNTIMES = ("onnx", "coreml", "pytorch")
ALLOWED_PRECISIONS = ("fp16", "fp32")


def _parse_runtimes(raw_runtimes: Any) -> list[str]:
    if not isinstance(raw_runtimes, (list, ListConfig)) or not raw_runtimes:
        raise ConfigError(f"runtimes must be a non-empty list from {ALLOWED_RUNTIMES}")
    runtimes: list[str] = []
    for item in raw_runtimes:
        name = str(item)
        if name not in ALLOWED_RUNTIMES:
            raise ConfigError(f"runtime '{name}' is not supported. Use one of: {ALLOWED_RUNTIMES}")
        if name not in runtimes:
            runtimes.append(name)
    return runtimes


def _validate_artifact_paths(cfg: DictConfig, runtimes: list[str]) -> None:
    if "onnx" in runtimes and cfg.onnx_path is not None:
        onnx_path = Path(cfg.onnx_path)
        if not onnx_path.is_file():
            raise ConfigError(f"onnx_path must be an existing file: {onnx_path}")
    if "coreml" in runtimes and cfg.coreml_path is not None:
        coreml_path = Path(cfg.coreml_path)
        if not coreml_path.is_dir():
            raise ConfigError(
                f"coreml_path must be an existing .mlpackage directory: {coreml_path}"
            )


def _validate_cfg(cfg: DictConfig) -> list[str]:
    runtimes = _parse_runtimes(cfg.runtimes)
    if cfg.device != "cpu":
        raise ConfigError(f"device '{cfg.device}' is not supported; use 'cpu'")
    if cfg.precision is not None and cfg.precision not in ALLOWED_PRECISIONS:
        raise ConfigError(
            f"precision '{cfg.precision}' is not supported. Use one of: {ALLOWED_PRECISIONS}"
        )
    if int(cfg.warmup) < 0:
        raise ConfigError(f"warmup must be >= 0, got {cfg.warmup}")
    if int(cfg.runs) < 1:
        raise ConfigError(f"runs must be >= 1, got {cfg.runs}")
    if cfg.threads is not None and int(cfg.threads) < 1:
        raise ConfigError(f"threads must be >= 1, got {cfg.threads}")
    if "coreml" in runtimes and sys.platform != "darwin":
        raise RuntimeError(
            "CoreML benchmark needs macOS; remove coreml from runtimes on this machine"
        )
    _validate_artifact_paths(cfg, runtimes)
    return runtimes


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _cpu_model() -> str:
    if sys.platform == "darwin":
        res = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=False,
        )
        brand = res.stdout.strip()
        if brand:
            return brand
    return platform.processor() or platform.machine()


def _environment() -> dict[str, Any]:
    cpu_count = os.cpu_count()
    load_avg: list[float] | None = None
    if hasattr(os, "getloadavg"):
        load_avg = [round(v, 2) for v in os.getloadavg()]
        if cpu_count and load_avg[0] > 0.5 * cpu_count:
            log.warning(
                "high CPU load average (1m=%.2f on %d logical CPUs); timings may be noisy",
                load_avg[0],
                cpu_count,
            )
    return {
        "os": platform.platform(),
        "cpu": _cpu_model(),
        "logical_cpus": cpu_count,
        "load_avg": load_avg,
        "torch": torch.__version__,
        "onnxruntime": _pkg_version("onnxruntime"),
        "coremltools": _pkg_version("coremltools"),
    }


def _bev_cells(
    student: LoadedStudent, example: dict[str, torch.Tensor]
) -> tuple[int | None, int | None]:
    bev = student.model.bev_encoder
    if not isinstance(bev, BevFormerEncoder):
        return None, None
    h, w = student.cfg["data"]["image_size"]
    ego2img = example[EGO2IMG][-1:]
    views = ViewGeometry(ego2img, focal_length(ego2img), (h, w))
    seen = int(SeenQueries.find(bev.points, views, all_cells=False).index.shape[1])
    total = int(bev.bev_size[0] * bev.bev_size[1])
    return seen, total


def _resolve_onnx_path(
    cfg: DictConfig, student: LoadedStudent, wrapper: ExportWrapper, out_dir: Path
) -> Path:
    if cfg.onnx_path is not None:
        return Path(cfg.onnx_path)
    examples = [example_inputs(student, seed) for seed in (0, 1, 2)]
    path = out_dir / f"{cfg.name}.onnx"
    export_onnx(wrapper, examples, path)
    return path


def _resolve_coreml_path(
    cfg: DictConfig,
    student: LoadedStudent,
    wrapper: ExportWrapper,
    out_dir: Path,
    *,
    detector: bool,
) -> Path:
    if cfg.coreml_path is not None:
        return Path(cfg.coreml_path)
    examples = [example_inputs(student, seed) for seed in (0, 1, 2)]
    path = out_dir / f"{cfg.name}.mlpackage"
    fp16 = not detector and cfg.precision != "fp32"
    export_coreml(wrapper, examples, path, fp16=fp16)
    return path


def _run_runtime(
    runtime: str,
    cfg: DictConfig,
    student: LoadedStudent,
    wrapper: ExportWrapper,
    example: dict[str, torch.Tensor],
    out_dir: Path,
    *,
    seen_cells: int | None,
    total_cells: int | None,
) -> RuntimeResult:
    warmup = int(cfg.warmup)
    runs = int(cfg.runs)
    threads = int(cfg.threads) if cfg.threads is not None else None
    detector = student.model.bev_encoder is not None
    if runtime == "onnx":
        path = _resolve_onnx_path(cfg, student, wrapper, out_dir)
        note = f"static_shapes=False (seen_cells={seen_cells})" if seen_cells is not None else ""
        return benchmark_onnx(
            path,
            onnx_feeds(example, wrapper.input_names),
            wrapper.output_names,
            warmup=warmup,
            runs=runs,
            threads=threads,
            note=note,
        )
    if runtime == "coreml":
        path = _resolve_coreml_path(cfg, student, wrapper, out_dir, detector=detector)
        suffix = ", fp32" if cfg.coreml_path is None else ""
        note = (
            f"static_shapes=True (all_cells={total_cells}{suffix})"
            if total_cells is not None
            else ""
        )
        return benchmark_coreml(
            path,
            coreml_feeds(example, wrapper.input_names),
            wrapper.output_names,
            warmup=warmup,
            runs=runs,
            threads=threads,
            note=note,
        )
    note = f"static_shapes=False (seen_cells={seen_cells})" if seen_cells is not None else ""
    inputs = [example[n] for n in wrapper.input_names]
    return benchmark_pytorch(wrapper, inputs, warmup=warmup, runs=runs, threads=threads, note=note)


def benchmark(cfg: DictConfig) -> BenchmarkResult:
    runtimes = _validate_cfg(cfg)
    student = load_student(cfg.ckpt)
    detector = student.model.bev_encoder is not None
    if detector and "coreml" in runtimes and cfg.precision == "fp16":
        raise ConfigError("a detector exports to CoreML in fp32 only; remove precision=fp16")

    wrapper = ExportWrapper(student.model).eval()
    example = example_inputs(student, int(cfg.seed))
    with torch.no_grad():
        wrapper(*(example[n] for n in wrapper.input_names))
    seen_cells, total_cells = _bev_cells(student, example)
    input_shapes = {name: list(example[name].shape) for name in wrapper.input_names}
    env = _environment()

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info("inputs %s (seen_cells_per_camera=%s)", input_shapes, seen_cells)
    results = [
        _run_runtime(
            rt,
            cfg,
            student,
            wrapper,
            example,
            out_dir,
            seen_cells=seen_cells,
            total_cells=total_cells,
        )
        for rt in runtimes
    ]
    report_path = out_dir / "benchmark.json"
    result = BenchmarkResult(
        ckpt=str(cfg.ckpt),
        out_path=report_path,
        input_shapes=input_shapes,
        seen_cells_per_camera=seen_cells,
        environment=env,
        results=results,
    )
    write_report(result, report_path)
    log.info("\n%s", format_table(results))
    log.info("wrote %s", report_path)
    return result


@hydra.main(config_path=str(CONFIG_DIR), config_name="benchmark", version_base="1.3")
def main(cfg: DictConfig) -> None:  # pragma: no cover - thin entry point
    benchmark(cfg)


if __name__ == "__main__":  # pragma: no cover
    main()
