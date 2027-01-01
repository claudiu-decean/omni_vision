# Test plan 36: Staged pipeline with BEVFormer v2

Spec: ./spec.md · Issue: (after approval)
Commands: all tests `make test` · integration only `uv run --extra cpu --extra export pytest -m integration`
Markers: as in spec 2 (`integration`, `mps`, `slow`, `network`). IDs restart at TC1 for this spec.

| ID | AC | Level | Test | File | Status |
|---|---|---|---|---|---|
| TC1 | AC1.1 | integration | test_pipeline_two_stages_detector_starts_from_backbone_weights | tests/integration/test_pipeline.py | green |
| TC2 | AC1.1 | unit | test_stages_run_in_dependency_order_with_quoted_overrides | tests/unit/test_pipeline_runner.py | green |
| TC3 | AC1.2 | unit | test_frozen_encoder_unchanged_no_grad_eval_mode | tests/unit/test_freeze.py | green |
| TC4 | AC1.2 | unit | test_frozen_batchnorm_and_droppath_stay_fixed | tests/unit/test_freeze.py | green |
| TC5 | AC1.3 | unit | test_unfrozen_encoder_trains_with_backbone_lr | tests/unit/test_freeze.py | green |
| TC6 | AC1.1 | unit | test_init_loads_only_named_modules_and_prefers_ema | tests/unit/test_init_from.py | green |
| TC7 | AC1.4 | unit | test_existing_ckpt_skips_stage | tests/unit/test_pipeline_runner.py | green |
| TC8 | AC1.5 | integration | test_resume_skips_finished_and_continues_from_last | tests/integration/test_pipeline.py | green |
| TC9 | AC1.5 | unit | test_resume_with_changed_config_lists_differences | tests/unit/test_pipeline_state.py | green |
| TC10 | AC1.6 | unit | test_failed_stage_stops_pipeline_and_is_named | tests/unit/test_pipeline_runner.py | green |
| TC11 | AC1.7 | unit | test_bad_reference_cycle_or_module_fails_before_training | tests/unit/test_pipeline.py | green |
| TC12 | AC1.7 | unit | test_shape_mismatch_between_stages_fails_before_training | tests/unit/test_pipeline.py | green |
| TC13 | AC1.8 | unit | test_different_val_splits_fail_before_training | tests/unit/test_pipeline.py | green |
| TC14 | AC2.1 | integration | test_swapping_bev_encoder_in_config_trains | tests/integration/test_detector_train.py | green |
| TC15 | AC2.2 | contract | test_every_component_has_a_case, test_neck_contract, test_bev_encoder_contract | tests/contracts/ | green |
| TC16 | AC2.3 | unit | test_contract_violation_names_config_path_and_attribute, test_neck_contract_violation_names_config_path, test_task_contract_violation_names_config_path | tests/unit/test_omni_model.py | green |
| TC17 | AC2.4 | unit | test_non_timm_encoder_builds_and_runs, test_resnet18_backbone_builds_and_runs, test_reported_channels_and_strides_match_the_maps | tests/unit/test_omni_model.py, tests/unit/test_backbone.py | green |
| TC18 | AC2.5 | integration | test_removing_perspective_task_drops_head_and_loss | tests/integration/test_detector_train.py | green |
| TC19 | AC3.1 | integration | test_multiview_sample_keys_and_shapes | tests/integration/test_nuscenes_multiview.py | green |
| TC20 | AC3.2 | unit | test_projection_known_answer_after_resize_and_crop | tests/unit/test_geometry.py | green |
| TC21 | AC3.2 | unit | test_projection_uses_camera_time_ego_pose | tests/unit/test_geometry.py | green |
| TC22 | AC3.3 | integration | test_official_split_mini_and_trainval_counts | tests/integration/test_nuscenes.py | green |
| TC23 | AC3.4 | integration | test_boxes_ten_classes_ego_frame_and_velocity | tests/integration/test_nuscenes_multiview.py | green |
| TC24 | AC3.5 | integration | test_scene_start_history_is_invalid_not_other_scene | tests/integration/test_nuscenes_multiview.py | green |
| TC25 | AC3.6 | integration | test_missing_annotation_table_shows_layout | tests/integration/test_nuscenes_multiview.py | green |
| TC26 | AC3.7 | unit + integration | existing PoC suite, plus test_poc_first_step_loss_unchanged | tests/unit/test_lightning_module.py | green |
| TC27 | AC4.1 | unit | test_detector_output_shapes_per_layer | tests/unit/test_detr_head.py | green |
| TC28 | AC4.1 | unit | test_box_encode_decode_round_trip | tests/unit/test_boxes.py | green |
| TC29 | AC4.1 | unit | test_deformable_sampling_known_values_and_masking | tests/unit/test_deformable.py | green |
| TC30 | AC4.2 | unit | test_total_is_weighted_bev_plus_perspective_and_logged | tests/unit/test_perspective_task.py | green |
| TC31 | AC4.2 | unit | test_hungarian_known_assignment_and_masked_velocity | tests/unit/test_matcher.py | green |
| TC32 | AC4.3 | unit | test_perspective_gradients_reach_encoder_only_if_trainable | tests/unit/test_perspective_task.py | green |
| TC33 | AC4.3 | unit | test_perspective_targets_known_box_and_focal_scaling | tests/unit/test_perspective.py | green |
| TC34 | AC4.4 | unit | test_empty_sample_loss_is_finite | tests/unit/test_detect_3d.py | green |
| TC35 | AC4.5 | unit | test_warp_aligns_static_object_under_ego_motion | tests/unit/test_temporal.py | green |
| TC36 | AC4.5 | unit | test_history_has_no_gradient_and_single_frame_works | tests/unit/test_temporal.py | green |
| TC37 | AC4.6 | integration | test_detector_50_steps_loss_decreases | tests/integration/test_detector_train.py | green |
| TC39 | AC5.1 | integration | test_validation_logs_map_nds_tp_errors | tests/integration/test_detector_train.py | green |
| TC40 | AC5.2 | unit | test_metrics_match_devkit_reference | tests/unit/test_nuscenes_metric.py | green |
| TC41 | AC5.1 | unit | test_metric_no_predictions_no_ground_truth_and_ranges | tests/unit/test_nuscenes_metric.py | green |
| TC42 | AC5.3 | integration | test_best_checkpoint_has_highest_nds | tests/integration/test_detector_train.py | green |
| TC43 | AC5.4 | integration | test_eval_detector_writes_metrics_results_and_bev_images | tests/integration/test_eval_detector.py | green |
| TC44 | AC5.5 | integration | replaced by spec 81, TC6, TC10 and TC19 | tests/integration/test_export_detector.py | replaced |
| TC45 | AC6.1 | integration | test_mps_detector_smoke_frozen_and_finetuned (marker mps) | tests/integration/test_mps_smoke.py | green |
| TC46 | AC6.1 | e2e (manual) | full pipeline on the M6, 1 epoch per stage, both modes | evidence in status.md | fine-tuned green; frozen accepted as it is, see status.md |
| TC47 | AC6.2 | e2e (manual) | overfit 10 nuScenes samples to mAP ≥ 0.5 | evidence in status.md | green |
| TC48 | NFR numerics | unit | test_geometry_stays_float32_under_autocast | tests/unit/test_geometry.py | green |
| TC49 | NFR security | unit | test_stage_command_without_shell_and_redacted_state | tests/unit/test_pipeline_state.py | green |
| TC50 | NFR perf-CI | CI | the tests take under 5 minutes | .github/workflows/ci.yml | green |
| TC51 | NFR perf-train, memory | manual | step time and peak memory, both modes, on the M6 | evidence in status.md | green |
| TC52 | NFR observability | integration | test_pipeline_state_file_and_shared_run_tag | tests/integration/test_pipeline.py | green |

## Fixtures and test data
- `fake_nuscenes`, extended with ego poses, intrinsics, annotations and one empty sample. Existing tests must still pass with it.
- `synthetic_multiview`: random boxes drawn into six simulated cameras.
- `tiny_detector_overrides`: ConvNeXt-atto, 64×128 images, 10×10 BEV, one layer, 20 queries.
- `tests/reference/nuscenes_metric.json`: synthetic boxes with the devkit's results, generated by `scripts/make_metric_reference.py` in an isolated environment. No nuScenes data.

## Manual checks
- Before any model code: overlay real boxes on the six images of 5 nuScenes samples, and inspect them (part of AC3.2).
- After TC46: run the official devkit on the results file and compare mAP and NDS with ours.

## Open questions
- None beyond spec Q1–Q4.
