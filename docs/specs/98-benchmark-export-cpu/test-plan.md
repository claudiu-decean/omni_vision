# Test plan: CPU runtime benchmark for exported models (ONNX & CoreML)

Spec: ./spec.md
Commands: all tests `make test` · integration only `uv run --extra cpu --extra export pytest -m integration`
IDs restart at TC1 for this spec.

| ID | AC | Level | Test | File | Status |
|---|---|---|---|---|---|
| TC1 | AC1.3 | unit | `test_summarize_computes_percentiles_and_fps` | tests/unit/test_benchmark.py | green |
| TC2 | AC1.3 | unit | `test_measure_runs_warmup_then_timed_runs` | tests/unit/test_benchmark.py | green |
| TC3 | AC1.5 | unit | `test_config_validation_rejects_invalid_options` (bad runtime, empty runtimes, bad device, `warmup < 0`, `runs < 1`, `threads < 1`, detector + `precision=fp16`) | tests/unit/test_benchmark.py | green |
| TC4 | AC1.5 | unit | `test_coreml_rejected_on_non_macos` (monkeypatch `sys.platform = "linux"`) | tests/unit/test_benchmark.py | green |
| TC5 | AC1.4 | unit | `test_format_table_and_json_report_schema` | tests/unit/test_benchmark.py | green |
| TC6 | AC1.2 | unit | `test_reuses_existing_paths_without_reexporting` (monkeypatch `export_onnx`/`export_coreml` to fail if called) | tests/unit/test_benchmark.py | green |
| TC7 | AC1.3 | unit | `test_non_finite_output_raises` | tests/unit/test_benchmark.py | green |
| TC8 | AC1.1, AC1.3, AC1.4 | integration | `test_benchmark_detector_onnx_and_pytorch_cpu` (tiny `bevformer_v2` checkpoint with history) | tests/integration/test_benchmark.py | green |
| TC9 | AC1.1, AC1.3, AC1.4 | integration, macOS | `test_benchmark_detector_coreml_cpu_only` (tiny `bevformer_v2` checkpoint, verifies `CPU_ONLY` and `static_shapes` note) | tests/integration/test_benchmark.py | green |
| TC10 | AC1.1, AC1.2 | integration | `test_benchmark_student_reuses_exported_onnx` (uses `tiny_ckpt` fixture) | tests/integration/test_benchmark.py | green |
| TC11 | AC1.1 | integration | `test_benchmark_threads_override_restores_torch_threads` | tests/integration/test_benchmark.py | green |
| TC12 | AC2.1 | manual | Full-size trained `bevformer_v2_small` (`/Users/claudiudecean/work/repos/omni_vision/outputs/full_frozen/checkpoints/best.ckpt`) benchmarked on Apple M6 CPU for ONNX (`CPUExecutionProvider`), CoreML (`CPU_ONLY`), and PyTorch CPU; results recorded in `status.md` | status.md | green |
