# Test plan: Every model exports to ONNX and CoreML by default

Spec: ./spec.md
Commands: all tests `make test` · integration only `uv run --extra cpu --extra export pytest -m integration`
IDs restart at TC1 for this spec.

| ID | AC | Level | Test | File | Status |
|---|---|---|---|---|---|
| TC1 | AC2.3 | unit | test_lookup_equals_the_stable_sort (several rigs, one without any cell) | tests/unit/test_bev_rewrites.py | green |
| TC2 | AC2.3 | unit, `mps` | test_lookup_equals_the_stable_sort_on_mps | tests/unit/test_bev_rewrites.py | green |
| TC3 | AC2.1 | contract | test_component_exports_to_onnx[neck, bev_encoder, temporal, head] | tests/contracts/test_components.py | green |
| TC16 | AC2.1 | contract, macOS | test_component_exports_to_coreml[the same] (CPU alone and all units) | tests/contracts/test_components.py | green |
| TC17 | AC2.3 | unit | test_{attention,ipm,warp}_equals_the_earlier_code (bit-identical) | tests/unit/test_bev_rewrites.py | passed in T1; removed in T5 with its copies of the earlier code |
| TC18 | AC1.6 | integration, macOS | test_attention_is_right_on_the_coreml_cpu. Full-size attention with random, non-zero weights; must fail with the 4-D softmax | tests/integration/test_export_detector.py | green |
| TC19 | AC1.6 | integration, macOS | test_detector_coreml_matches_pytorch[bevformer_v2, ipm; with and without history; CPU alone and all units; two rigs] | tests/integration/test_export_detector.py | green |
| TC4 | AC1.3, AC1.4 | unit | test_a_task_exports_all_its_outputs_unless_it_says_otherwise, test_training_only_tasks_are_left_out | tests/unit/test_export.py | green |
| TC5 | AC1.3 | unit | test_the_export_gives_scores_and_decoded_boxes_of_the_last_layer | tests/unit/test_detect_3d.py | green |
| TC6 | AC1.1, AC1.3 | integration | test_detector_onnx_matches_pytorch[bevformer_v2, ipm; with and without history] | tests/integration/test_export_detector.py | green |
| TC7 | AC1.2 | integration | test_detector_onnx_works_with_another_rig[more cells, none] | tests/integration/test_export_detector.py | green |
| TC8 | AC1.4 | integration | test_exported_detector_has_no_perspective_head | tests/integration/test_export_detector.py | green |
| TC9 | AC1.5 | integration | The existing TC45, TC46 and TC48 of spec 2, unchanged | tests/integration/test_export.py | exists |
| TC10 | AC1.7 | integration | test_fp16_export_of_a_detector_is_rejected (replaces TC44 of spec 36) | tests/integration/test_eval_detector.py | green |
| TC11 | AC1.1 | unit | test_parity_compares_an_angle_as_an_angle | tests/unit/test_export.py | green |
| TC12 | AC1.1 | unit | test_only_training_tasks_is_an_error | tests/unit/test_export.py | green |
| TC13 | AC2.2 | integration | test_every_experiment_exports | tests/integration/test_export.py | green |
| TC14 | AC1.1, NFR | manual | Full-size `bevformer_v2` and `bevformer_v2_base`: ONNX and CoreML, parity on real calibrations of several samples, time and memory | status.md | planned |
| TC15 | NFR | manual | Time of `make test` and of a training step, before and after | status.md | planned |
| TC20 | AC1.1 | integration | test_the_wrapper_handles_history_like_the_model | tests/integration/test_export_detector.py | green |
| TC21 | AC1.2 | integration | test_the_examples_differ_in_all_that_tracing_could_fix | tests/integration/test_export_detector.py | green |
| TC22 | AC1.1 | unit | test_onnx_parity_is_checked_on_every_example | tests/unit/test_export.py | green |
| TC23 | AC1.3 | unit | test_only_a_bev_task_loses_the_batch_axis | tests/unit/test_export.py | green |
| TC24 | AC1.6 | unit | test_coreml_parity_is_checked_on_every_unit_and_example | tests/unit/test_export.py | green |
| TC25 | AC1.6 | unit | test_coreml_parity_of_a_detector_compares_the_yaw_as_an_angle | tests/unit/test_export.py | green |
| TC26 | AC2.1 | unit, macOS | test_only_a_boolean_and_is_mapped | tests/unit/test_export.py | green |
