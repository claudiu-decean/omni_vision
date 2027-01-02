# Tasks: CPU runtime benchmark for exported models (ONNX & CoreML)

Spec: ./spec.md · Design: ./design.md · Test plan: ./test-plan.md
Verify command (all tasks): `make lint typecheck test` (run inside the worktree after `make setup`).

**Order:** T1 → T2 → T3. Single small PR (< 400 changed lines).
**Gate:** Do NOT create a GitHub issue, branch, or write production code before human approval of `spec.md` and `design.md`.
**Where:** All edits, tests, and commits happen in `../omni_vision.worktrees/benchmark-export-cpu`. Read checkpoints from the main checkout by absolute path; write nothing there.

## T1: Core benchmark module (covers AC1.3, AC1.4, AC1.5)
- Depends on: none
- [x] Failing unit tests TC1, TC2, TC5, TC7 in `tests/unit/test_benchmark.py`.
- [x] Implement `src/omni_vision/export/benchmark.py` (`LatencyStats`, `RuntimeResult`, `BenchmarkResult`, `summarize`, `measure`, `benchmark_onnx`, `benchmark_coreml`, `benchmark_pytorch`, `format_table`, `write_report`).
- [x] Verify unit tests green.

## T2: CLI, Hydra config, and Makefile target (covers AC1.1–AC1.5)
- Depends on: T1
- [x] Failing unit tests TC3, TC4, TC6 and integration tests TC8–TC11 in `tests/unit/test_benchmark.py` and `tests/integration/test_benchmark.py`.
- [x] Add `configs/benchmark.yaml`, `src/omni_vision/cli/benchmark.py`, and `benchmark` target in `Makefile`.
- [x] Verify `make lint typecheck test` green.

## T3: Measure `bevformer_v2` CPU runtime and update docs (covers AC2.1)
- Depends on: T2
- [x] Run TC12 against `/Users/claudiudecean/work/repos/omni_vision/outputs/full_frozen/checkpoints/best.ckpt` on Apple M6 CPU (ONNX `CPUExecutionProvider`, CoreML `CPU_ONLY`, PyTorch CPU); record input shapes, seen-cell count `L`, load time, latency stats, artifact sizes, and system load average in `status.md`.
- [x] Update `README.md` and `AGENTS.md` briefly with the `make benchmark` command.
- [x] Run `make lint typecheck test` and self-verify before opening PR.

## Coverage check
| AC / NFR | Tasks | Test cases |
|---|---|---|
| AC1.1 | T2 | TC8–TC11 |
| AC1.2 | T2 | TC6, TC10 |
| AC1.3 | T1, T2 | TC1, TC2, TC7, TC8, TC9 |
| AC1.4 | T1, T2 | TC5, TC8, TC9 |
| AC1.5 | T2 | TC3, TC4 |
| AC2.1 | T3 | TC12 |
