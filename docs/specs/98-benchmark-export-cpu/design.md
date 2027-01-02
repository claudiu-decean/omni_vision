# Design: CPU runtime benchmark for exported models (ONNX & CoreML)

- **Spec:** ./spec.md · **Status:** Approved (2027-01-02, @claudiu-decean) · **Date:** 2027-01-02
- **Related:** [ADR-0007 Components must be exportable](../../adr/0007-components-must-be-exportable.md), [Spec 81](../81-exportable-models/spec.md)

## Context
| Today | Effect | Change |
|---|---|---|
| `cli.export` exports ONNX and CoreML with parity checks, but does not measure runtime | CPU latency comparisons rely on ad-hoc scripts | Add `export/benchmark.py` and `cli/benchmark.py` |
| Spec 81 recorded rough timings during an active training run | Numbers are noisy and not reproducible | Record `os.getloadavg()`, warn under load, separate load time from inference, run warmup + timed loops |
| ONNX and CoreML detectors differ in attention graph (`static_shapes=False` vs `True`) | Unannotated comparisons are misleading | Record `seen_cells_per_camera` and runtime `notes` in `benchmark.json` and table |

## Architecture
```mermaid
flowchart LR
  CK[(checkpoint)] --> LS[load_student]
  LS --> EX[example_inputs seed=0]
  LS --> W[ExportWrapper eval]
  EX --> P{existing path?}
  P -->|no| E[export_onnx / export_coreml]
  P -->|yes| A[(.onnx / .mlpackage)]
  E --> A
  A --> L[Load / compile<br/>timed separately]
  EX --> F[Contiguous NumPy feeds<br/>outside timed loop]
  F --> M[Warmup + finiteness check<br/>+ timed perf_counter loop]
  W --> M
  L --> R[(benchmark.json<br/>+ summary table)]
  M --> R
```

## Key Algorithmic Caveat
For detectors (`bevformer_v2`):
- **ONNX** (`export/onnx.py`) exports with `static_shapes=False`: each camera attends only to its dynamic seen-cell count `L` derived from `ego2img`.
- **CoreML** (`export/coreml.py`) exports with `static_shapes=True`: each camera attends to all `Hb * Wb` BEV cells (e.g., `50×50 = 2,500` for `bevformer_v2_small`, `200×200 = 40,000` for `bevformer_v2_base`), and accepts `history_valid` as `int32` (`0`/`1`).

Both `benchmark.json` (via `seen_cells_per_camera` and per-runtime `notes`) and the printed table must surface this difference so numbers are never misinterpreted as identical graphs.

## Files to Add / Update
| File | Responsibility |
|---|---|
| `configs/benchmark.yaml` | Hydra config (`output_subdir: null`, `chdir: false`, matching `configs/export.yaml`): `ckpt`, `runtimes`, `device`, `precision`, `warmup`, `runs`, `threads`, `seed`, `name`, `out_dir`, `onnx_path`, `coreml_path` |
| `src/omni_vision/export/benchmark.py` | Data classes (`LatencyStats`, `RuntimeResult`, `BenchmarkResult`), `summarize`, `measure`, `benchmark_onnx`, `benchmark_coreml`, `benchmark_pytorch`, `format_table`, `write_report` |
| `src/omni_vision/cli/benchmark.py` | Config validation, artifact reuse/export orchestration, env metadata collection, `benchmark(cfg: DictConfig) -> BenchmarkResult`, `@hydra.main` entry point |
| `Makefile` | Add `benchmark` target to `.PHONY` and recipe `$(RUN) python -m omni_vision.cli.benchmark $(ARGS)` |
| `tests/unit/test_benchmark.py` | Unit tests TC1–TC7 |
| `tests/integration/test_benchmark.py` | Integration tests TC8–TC11 |
| `README.md`, `AGENTS.md` | Brief usage docs added in T3 |

## Interfaces
### `src/omni_vision/export/benchmark.py`
```python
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
    runtime: str            # "onnx" | "coreml" | "pytorch"
    provider: str           # e.g. "CPUExecutionProvider", "CPU_ONLY", "cpu"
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
```
- `summarize(times_ms: Sequence[float]) -> LatencyStats`
- `measure(fn: Callable[[], Sequence[Array]], *, warmup: int, runs: int) -> LatencyStats` — runs `warmup` calls (checking all returned arrays are finite once on the first warmup or first timed run when `warmup == 0`), then `runs` timed calls with `time.perf_counter()`.
- `benchmark_onnx(path: Path, feeds: Mapping[str, Array], output_names: Sequence[str], *, warmup: int, runs: int, threads: int | None, note: str = "") -> RuntimeResult`
- `benchmark_coreml(path: Path, feeds: Mapping[str, Array], output_names: Sequence[str], *, warmup: int, runs: int, threads: int | None, note: str = "") -> RuntimeResult`
- `benchmark_pytorch(wrapper: ExportWrapper, inputs: Sequence[Tensor], *, warmup: int, runs: int, threads: int | None, note: str = "") -> RuntimeResult`
- `format_table(results: Sequence[RuntimeResult]) -> str`
- `write_report(result: BenchmarkResult, path: Path) -> Path`

### Thread Handling
| Runtime | Behavior when `threads` is set | Behavior when `threads` is `None` |
|---|---|---|
| ONNX Runtime | `ort.SessionOptions()` with `graph_optimization_level = ORT_ENABLE_ALL`, `intra_op_num_threads = threads`, `inter_op_num_threads = 1` | `ORT_ENABLE_ALL`, runtime default thread pool |
| CoreML | CoreML does not expose a thread-count knob; `threads` is ignored and recorded as `None` with a note | `ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_ONLY)` |
| PyTorch | Temporarily call `torch.set_num_threads(threads)` and restore the previous value in `finally` | Keep current `torch.get_num_threads()` |

### Artifact Size
- `.onnx`: file size in MB (`path.stat().st_size / (1024 * 1024)`).
- `.mlpackage`: recursive sum of all regular files inside the directory in MB.
- `pytorch`: `None`.

## Error Handling and Edge Cases
| Case | Behavior |
|---|---|
| Unknown runtime or empty `runtimes` | `ConfigError` before loading checkpoint |
| `device != "cpu"` | `ConfigError` |
| `warmup < 0`, `runs < 1`, or `threads < 1` | `ConfigError` |
| Detector with `precision=fp16` | `ConfigError` (consistent with `cli.export`) |
| `coreml` requested on non-macOS | `RuntimeError` |
| Existing `onnx_path` / `coreml_path` passed | Skip export and benchmark that path directly; fail clearly if path does not exist |
| Non-finite output (`NaN` / `inf`) | Raise `RuntimeError` identifying the runtime |
| High background CPU load | Log `os.getloadavg()` in `environment.load_avg`; emit warning if 1-min load average > `0.5 * logical_cpus` |

## Security
No new dependency, no network access, checkpoints loaded via `training.checkpoint.load_student` (`weights_only=True`).

## Observability
Logs resolved input shapes, seen-cell count `L` (for detectors), load average warning when noisy, readable latency table, and the path to `benchmark.json`.

## Risks
| Risk | Mitigation |
|---|---|
| Active training run skews CPU timings on developer Mac | Check and record `os.getloadavg()`; warn when load is high |
| CoreML compile/load time dominates short runs | Separate `load_ms` from timed `measure()` loop after warmup |
| `coremltools` warns about newer `torch 2.16` | Existing parity check during export verifies correctness |
| Slow test suite | Integration tests use tiny models only (< 20 s total) |
