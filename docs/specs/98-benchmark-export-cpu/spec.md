# Spec 0001: CPU runtime benchmark for exported models (ONNX & CoreML)

- **Status:** Approved (2027-01-02, @claudiu-decean)
- **Author:** Antigravity (agent) · **Approver:** @claudiu-decean · **Date:** 2027-01-02
- **Issue:** https://github.com/claudiu-decean/omni_vision/issues/98

## Problem
Spec 81 made detectors (`bevformer_v2`, `ipm`) and distilled students exportable to ONNX and CoreML, and recorded rough ad-hoc timings taken while a training run was active. There is no reproducible command to measure and compare CPU inference runtime across ONNX Runtime (`CPUExecutionProvider`) and CoreML (`ComputeUnit.CPU_ONLY`) for `bevformer_v2` (or any checkpoint) with controlled warmup, timed iterations, separated load time, and structured output.

## Goals
- `make benchmark ARGS="ckpt=<path>"` (`python -m omni_vision.cli.benchmark`) benchmarks any exportable checkpoint on CPU across ONNX Runtime and CoreML (and optionally PyTorch CPU), exporting missing formats or reusing existing exported artifacts.
- Produces reproducible latency statistics (median, mean, std, p95, min, max in ms; FPS), separate load/compile time, artifact size, input shapes, and hardware/runtime metadata in both a console summary table and `benchmark.json`.
- Measure and record real CPU runtimes for trained `bevformer_v2` (`/Users/claudiudecean/work/repos/omni_vision/outputs/full_frozen/checkpoints/best.ckpt`, `448×800`, 6 cameras, `history=[-1]`).

## Non-goals
- GPU, MPS, or Neural Engine benchmarking (CPU only for this spec; `device: cpu`).
- Model optimization, quantization, or streaming-BEV export changes.
- Running full-size `bevformer_v2` benchmarks in CI (CI tests use tiny models only; real measurements run locally on macOS and are recorded in `status.md`).

## Users and stories
### S1: Benchmark exported ONNX & CoreML runtimes on CPU
As a deployment engineer, I want one reproducible command to measure CPU latency of exported ONNX and CoreML models, so that I can compare runtimes accurately without ad-hoc scripts.

**Acceptance criteria**
- AC1.1: Given any exportable checkpoint (detector such as `bevformer_v2`/`ipm`, or distilled student), when `cli.benchmark` runs with `runtimes=[onnx]` (or `[onnx, coreml]` on macOS, or including `pytorch`), then it exports missing formats via the existing `export_onnx` / `export_coreml` paths (verifying parity) and measures CPU inference latency (`CPUExecutionProvider` for ONNX, `ComputeUnit.CPU_ONLY` for CoreML, CPU `inference_mode` for PyTorch).
- AC1.2: Given `onnx_path` and/or `coreml_path`, when `cli.benchmark` runs, then it skips exporting those formats and benchmarks the provided artifacts directly.
- AC1.3: Given warmup (`warmup >= 0`, default `3`) and timed runs (`runs >= 1`, default `15`), then inputs are converted to contiguous NumPy arrays outside the timed loop, load/compile time (`load_ms`) is reported separately from inference latency (`median_ms`, `mean_ms`, `std_ms`, `p95_ms`, `min_ms`, `max_ms`, `fps`), and outputs are checked to be finite once during warmup.
- AC1.4: When benchmarking finishes, it writes `<out_dir>/benchmark.json` containing checkpoint path, input shapes, environment metadata (OS, CPU, logical CPUs, load average, torch/onnxruntime/coremltools versions), and per-runtime metrics (including artifact `size_mb`, `threads`, and `notes` recording CoreML's `static_shapes=True` difference for detectors), and logs a readable summary table.
- AC1.5: Invalid config fails fast with `ConfigError` (unknown runtime, empty `runtimes`, `device != "cpu"`, `warmup < 0`, `runs < 1`, `threads < 1`, detector with `precision=fp16`); requesting `coreml` on non-macOS fails with `RuntimeError`.

### S2: Measured `bevformer_v2` CPU baseline
As an ML engineer, I want verified CPU runtime numbers for our trained `bevformer_v2` detector on Apple M6, so that I know the real ONNX vs CoreML CPU cost before optimizing.

**Acceptance criteria**
- AC2.1: Full-size trained `bevformer_v2_small` checkpoint (`/Users/claudiudecean/work/repos/omni_vision/outputs/full_frozen/checkpoints/best.ckpt`) is benchmarked on Apple M6 CPU for ONNX (`CPUExecutionProvider`), CoreML (`CPU_ONLY`), and PyTorch CPU, with results, input shapes, seen-cell count `L`, and system-load notes recorded in `status.md`.

## Non-functional requirements
| Area | Requirement |
|---|---|
| Reliability | Outputs checked for finiteness; `load_ms` isolated from inference timings; background load average logged |
| Performance | Integration tests use tiny models and stay fast (< 20 s) |
| Quality | Strict `mypy`, `ruff`, `>=80%` coverage |
| Security | No new dependencies; checkpoints load with `weights_only=True` |

## Open questions
| # | Question | Recommendation | Owner |
|---|---|---|---|
| Q1 | (Resolved 2027-01-02) Default `runtimes` in `configs/benchmark.yaml` | `[onnx, coreml]`; pass `runtimes=[onnx,coreml,pytorch]` for the PyTorch baseline (`coreml` raises `RuntimeError` on non-macOS like `cli.export`) | @claudiu-decean |
| Q2 | (Resolved 2027-01-02) Which `bevformer_v2` variants to record in TC12 | `bevformer_v2_small` (`T=2`, `448×800`, `/Users/claudiudecean/work/repos/omni_vision/outputs/full_frozen/checkpoints/best.ckpt`) | @claudiu-decean |
| Q3 | (Resolved 2027-01-02) Include ORT thread sweep in TC12? | Yes: `threads=1,4,default` reusing the exported ONNX artifact | @claudiu-decean |
