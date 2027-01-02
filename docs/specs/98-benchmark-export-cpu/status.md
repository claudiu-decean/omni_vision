# Status: 0001 CPU runtime benchmark for exported models (ONNX & CoreML)

- **Track:** Full
- **Current phase:** Build / Self-verify
- **Owner:** @claudiu-decean / agent: Antigravity
- **Spec:** ./spec.md · **Design:** ./design.md · **Test plan:** ./test-plan.md · **Tasks:** ./tasks.md
- **Issue:** https://github.com/claudiu-decean/omni_vision/issues/98
- **Branch:** `feat/98-benchmark-export-cpu`
- **Worktree:** `../omni_vision.worktrees/benchmark-export-cpu`
- **PR:** https://github.com/claudiu-decean/omni_vision/pull/99

## Gate log
| Date | Phase | Result | Evidence |
|---|---|---|---|
| 2027-01-02 | Specify, Design, Test plan, Plan | drafted | Written together in worktree because `/plan` was requested before a spec existed |
| 2027-01-02 | Specify, Design | approved by @claudiu-decean | In-session approval with defaults: `runtimes=[onnx,coreml]`, `bevformer_v2_small` (`T=2`), ORT thread sweep (`1,4,default`) |
| 2027-01-02 | Build T1–T2 | green | `ruff check`, `mypy` (4 files), `pytest` (20 passed: 16 unit + 4 integration incl. CoreML `CPU_ONLY`) |
| 2027-01-02 | TC12 benchmark | done | `make benchmark` on `outputs/full_frozen/checkpoints/best.ckpt` (Apple M6 CPU, high background load noted below) |
| 2027-01-02 | Build / Self-verify | green | `make lint typecheck test`: ruff/format/mypy clean, 969 passed, 99.18% coverage |

## TC12: `bevformer_v2_small` CPU runtime results
- **Checkpoint:** `outputs/full_frozen/checkpoints/best.ckpt`
- **Inputs:** `image: [2, 6, 3, 448, 800]`, `ego2img: [2, 6, 4, 4]`, `ego_motion: [1, 4, 4]`, `history_valid: [1]` (`seed=0`, `seen_cells_per_camera=484`)
- **Environment:** `macOS-27.3.1-arm64-arm-64bit`, Apple M6 (12 logical CPUs), `torch 2.16.0`, `onnxruntime 1.32.0`, `coremltools 9.0`
- **Protocol:** Main run `warmup=3, runs=15`; ORT thread sweep `warmup=2, runs=10` reusing `bevformer_v2.onnx`

| Runtime | Provider | Threads | Size (MB) | Load (ms) | Median (ms) | Mean ± Std (ms) | p95 (ms) | Min / Max (ms) | FPS | 1m/5m/15m Load | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| ONNX | `CPUExecutionProvider` | default | 165.6 | 694.5 | 5567.2 | 5351.1 ± 694.4 | 6098.8 | 3500.9 / 6185.9 | 0.18 | 8.91 / 8.39 / 7.83 | `static_shapes=False (seen_cells=484)` |
| ONNX | `CPUExecutionProvider` | 4 | 165.6 | 833.6 | 6423.5 | 6417.9 ± 277.0 | 6857.7 | 5998.8 / 7059.6 | 0.16 | 9.90 / 10.31 / 9.70 | `static_shapes=False (seen_cells=484)` |
| ONNX | `CPUExecutionProvider` | 1 | 165.6 | 848.2 | 15611.7 | 14833.2 ± 1720.3 | 16216.8 | 10093.1 / 16351.2 | 0.06 | 9.82 / 10.49 / 9.58 | `static_shapes=False (seen_cells=484)` |
| CoreML | `CPU_ONLY` | default | 175.8 | 6472.8 | 7333.4 | 7236.3 ± 1002.7 | 8618.0 | 4576.5 / 8810.6 | 0.14 | 8.91 / 8.39 / 7.83 | `static_shapes=True (all_cells=2500, fp32)` |
| PyTorch | `cpu` | 2 | - | 0.0 | 4196.1 | 4176.4 ± 232.1 | 4411.8 | 3431.6 / 4474.3 | 0.24 | 8.91 / 8.39 / 7.83 | `static_shapes=False (seen_cells=484)` |

### Follow-up: `bevformer_v2` with `convnextv2_atto` (untrained noisy checkpoint)
- **Params:** `3,386,760` backbone / `19,575,672` total (`448×800`, 6 cameras, `T=2`, `seen_cells_per_camera=484`)
- **CoreML fix:** Added `aten.addcmul.default` decomposition in `src/omni_vision/export/coreml.py` (used by ConvNeXt V2 `GlobalResponseNorm`) + regression test `test_addcmul_exports_to_coreml` in `tests/unit/test_export.py`.
- **Load average:** `9.56 / 11.50 / 11.20` (`warmup=3, runs=15`)

| Runtime | Provider | Threads | Size (MB) | Load (ms) | Median (ms) | Mean ± Std (ms) | p95 (ms) | Min / Max (ms) | FPS | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ONNX | `CPUExecutionProvider` | default | 71.4 | 519.1 | 2586.0 | 2662.9 ± 309.4 | 3190.1 | 2199.0 / 3434.8 | 0.39 | `static_shapes=False (seen_cells=484)` |
| CoreML | `CPU_ONLY` | default | 82.0 | 5539.6 | 4906.5 | 4881.9 ± 346.8 | 5257.9 | 4064.0 / 5339.3 | 0.20 | `static_shapes=True (all_cells=2500, fp32)` |
| PyTorch | `cpu` | 2 | - | 0.0 | 1876.1 | 1871.1 ± 263.3 | 2158.5 | 1249.7 / 2645.7 | 0.53 | `static_shapes=False (seen_cells=484)` |

## Decisions
- 2027-01-02: Isolated detached worktree created at `../omni_vision.worktrees/benchmark-export-cpu` from `origin/main` (`1047f73`) before drafting any files, keeping the main checkout untouched.
- 2027-01-02: Resolved Q1 (`runtimes: [onnx, coreml]` default), Q2 (`bevformer_v2_small`, `T=2`), Q3 (ORT thread sweep `1,4,default`).
- 2027-01-02: Added `aten.addcmul.default` decomposition to `export/coreml.py` to support ConvNeXt V2 (`GlobalResponseNorm`) CoreML export.

## Open questions / risks
- High background CPU contention during TC12 (`load_avg` 8.91–9.90 on 12 logical CPUs; likely an active training job on the Mac), which explains the wide min-to-median spread (e.g., ONNX 3.5 s min vs 5.6 s median; CoreML 4.6 s min vs 7.3 s median). Re-run on an idle machine for clean absolute numbers.
- CoreML evaluates all `2500` BEV cells per camera (`static_shapes=True`, `fp32`), whereas ONNX and PyTorch attend to only `484` seen cells per camera (`static_shapes=False`).

## Follow-ups (out of scope)
- GPU / MPS / Neural Engine benchmarking.
- Streaming-BEV export benchmarking once streaming export lands.
