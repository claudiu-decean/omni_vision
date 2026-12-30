# Test plan 2: omni-vision PoC

Spec: ./spec.md · Issue: #2 (sub-issues #3–#12)
Commands: all tests `make test` · integration only `uv run pytest -m integration` · opt-in `-m network`, `-m mps`, `-m slow`
Markers: `integration` (filesystem/Hydra/MLflow/onnxruntime boundaries), `network` (real HF downloads, deselected by default), `mps` (needs Apple GPU, auto-skipped elsewhere), `slow`.

| ID | AC | Level | Test | File | Status |
|---|---|---|---|---|---|
| TC1 | AC1.1 | integration | test_compose_poc_distill_has_all_components_and_no_missing | tests/integration/test_config_compose.py | green |
| TC2 | AC1.1 | integration | test_every_config_group_option_composes | tests/integration/test_config_compose.py | green |
| TC3 | AC1.2 | unit | test_build_unknown_name_lists_available, test_build_error_names_config_path | tests/unit/test_registry.py | green |
| TC4 | AC1.2 | unit | test_register_duplicate_name_raises | tests/unit/test_registry.py | green |
| TC5 | AC1.2 | unit | test_build_passes_kwargs_and_extra, test_build_rejects_hydra_instantiate_keys | tests/unit/test_registry.py | green |
| TC6 | AC1.3 | integration | test_cli_override_applied_and_snapshotted | tests/integration/test_train_cli.py | green |
| TC7 | AC1.4 | integration | test_removing_task_drops_head_and_loss_and_trains | tests/integration/test_train_cli.py | green |
| TC8 | AC2.1 | unit | test_omni_model_returns_output_per_task_with_shapes | tests/unit/test_omni_model.py | green |
| TC9 | AC2.1 | unit | test_neck_dense_stride16_and_summary_dim | tests/unit/test_neck.py | green |
| TC10 | AC2.2 | unit | test_missing_modality_error_names_task_and_modality | tests/unit/test_omni_model.py | green |
| TC11 | AC2.3 | unit | test_dummy_lidar_encoder_fused_forward_succeeds | tests/unit/test_omni_model.py | green |
| TC12 | AC2.4 | integration | test_zero_shot_returns_label_and_score_per_image | tests/integration/test_eval_cli.py | green |
| TC13 | AC2.5 | unit | test_non_divisible_input_raises_stride_error | tests/unit/test_omni_model.py | green |
| TC14 | AC3.1 | unit | test_teachers_frozen_no_grad_unchanged_after_step | tests/unit/test_lightning_module.py | green |
| TC15 | AC3.1 | unit | test_teacher_stays_eval_after_module_train | tests/unit/test_teachers.py | green |
| TC16 | AC3.2 | unit | test_total_loss_is_weighted_sum_and_components_logged | tests/unit/test_lightning_module.py | green |
| TC17 | AC3.2 | unit | test_cosine_and_smooth_l1_losses_known_values | tests/unit/test_losses.py | green |
| TC18 | AC3.2 | unit | test_uncertainty_weighting_learnable_and_positive | tests/unit/test_losses.py | green |
| TC19 | AC3.3 | integration | test_50_steps_cpu_synthetic_loss_decreases | tests/integration/test_training_converges.py | green |
| TC20 | AC3.4 | unit | test_dense_loss_resizes_student_to_teacher_grid | tests/unit/test_distill_task.py | green |
| TC21 | AC3.5 | unit | test_pretrained_false_does_not_download | tests/unit/test_backbone.py | green |
| TC22 | AC4.1 | unit | test_trainer_cfg_maps_accelerator_and_precision | tests/unit/test_device.py | green |
| TC23 | AC4.1 | unit | test_mps_trainer_sets_mps_fallback_env | tests/unit/test_device.py | green |
| TC24 | AC4.2 | unit | test_unavailable_accelerator_fails_fast | tests/unit/test_device.py | green |
| TC25 | AC4.3 | unit | test_auto_prefers_cuda_then_mps_then_cpu_and_logs | tests/unit/test_device.py | green |
| TC26 | AC4.4 | e2e (manual) | make train-poc on M6 with nuScenes-mini, 1 epoch | n/a (evidence in status.md) | SigLIP2-only epoch passed; DINOv3 waits for HF access |
| TC27 | AC4.4 | integration | test_mps_smoke_train_steps (marker mps) | tests/integration/test_mps_smoke.py | green |
| TC28 | AC5.1 | integration | test_nuscenes_yields_only_camera_keyframes | tests/integration/test_nuscenes.py | green |
| TC29 | AC5.1 | integration | test_nuscenes_camera_filter_configurable | tests/integration/test_nuscenes.py | green |
| TC30 | AC5.1 | integration | test_nuscenes_split_scene_disjoint | tests/integration/test_nuscenes.py | green |
| TC31 | AC5.2 | integration | test_nuscenes_meta_fields_present | tests/integration/test_nuscenes.py | green |
| TC32 | AC5.3 | integration | test_nuscenes_missing_root_error_shows_layout_and_script | tests/integration/test_nuscenes.py | green |
| TC33 | AC5.4 | integration | test_image_folder_yields_images_and_empty_raises | tests/integration/test_image_folder.py | green |
| TC34 | AC5.4 | unit | test_transforms_output_448x256_in_unit_range | tests/unit/test_transforms.py | green |
| TC35 | AC5.5 | unit | test_waymo_stub_not_implemented_points_to_adapter | tests/unit/test_waymo_stub.py | green |
| TC36 | AC5.6 | integration | test_download_script_without_creds_exits_nonzero_with_instructions | tests/integration/test_download_script.py | green |
| TC37 | AC6.1 | integration | test_mlflow_run_has_config_sha_losses_ckpt_pca | tests/integration/test_tracking.py | green |
| TC38 | AC6.2 | unit | test_wandb_without_key_forces_offline | tests/unit/test_loggers.py | green |
| TC39 | AC6.3 | integration | test_logger_none_writes_nothing | tests/integration/test_tracking.py | green |
| TC40 | AC6.4 | integration | test_best_last_ckpt_saved_and_resume | tests/integration/test_tracking.py | green |
| TC41 | AC6.4 | unit | test_ckpt_loads_with_weights_only | tests/unit/test_checkpoint.py | green |
| TC42 | AC7.1 | integration | test_eval_writes_agreement_json_per_teacher | tests/integration/test_eval_cli.py | green |
| TC43 | AC7.2 | integration | test_eval_zero_shot_agreement_from_prompt_yaml | tests/integration/test_eval_cli.py | green |
| TC44 | AC7.3 | integration | test_eval_writes_n_pca_images | tests/integration/test_eval_cli.py | green |
| TC45 | AC8.1 | integration | test_onnx_export_opset17_parity_1e3 | tests/integration/test_export.py | green |
| TC46 | AC8.2 | integration | test_coreml_export_parity_fp16_relative_and_fp32_absolute (skipif not darwin) | tests/integration/test_export.py | green |
| TC47 | AC8.2 | unit | test_coreml_on_non_darwin_raises | tests/unit/test_export.py | green |
| TC48 | AC8.3 | integration | test_exported_graph_excludes_teachers | tests/integration/test_export.py | green |
| TC49 | AC9.1 | integration | test_cache_writes_fp16_shards_and_manifest | tests/integration/test_teacher_cache.py | green |
| TC50 | AC9.2 | integration | test_offline_mode_loads_no_teacher_and_matches_online | tests/integration/test_teacher_cache.py | green |
| TC51 | AC9.3 | integration | test_cache_manifest_mismatch_or_aug_raises | tests/integration/test_teacher_cache.py | green |
| TC52 | AC10.1 | CI | `make lint typecheck test build` green on ubuntu-latest, network deselected | .github/workflows/ci.yml | green (ci run 52759505370 on main) |
| TC53 | AC10.2 | manual | ruleset `protect-main` lists required checks (`gh api repos/.../rulesets`) | n/a | partial: Semgrep is not a required check |
| TC54 | AC10.3 | unit | test_gated_repo_without_token_raises_actionable_error | tests/unit/test_teachers_hf.py | green |
| TC55 | AC10.3 | integration | test_real_teachers_load_and_output_shapes (marker network) | tests/integration/test_real_teachers.py | SigLIP2 green locally; DINOv3 waits for HF access |
| TC56 | NFR-security | unit | test_config_snapshot_redacts_token_and_key_fields | tests/unit/test_loggers.py | green |
| TC57 | NFR-repro | unit | test_same_seed_same_first_step_loss_cpu | tests/unit/test_lightning_module.py | green |
| TC58 | NFR-observability | unit | test_throughput_and_memory_logged | tests/unit/test_callbacks.py | green |
| TC59 | NFR-perf-CI | CI | test job duration < 5 min (`pytest --durations`, CI timing) | .github/workflows/ci.yml | green |
| TC60 | NFR-observability | unit | test_non_finite_loss_stops_run_naming_task | tests/unit/test_lightning_module.py | green |
| TC61 | AC10.3 | unit | test_teacher_revisions_are_commit_hashes | tests/integration/test_config_compose.py | green |
| TC62 | AC8.3 | unit | test_load_student_builds_no_teacher_and_downloads_nothing | tests/unit/test_checkpoint.py | green |
| TC63 | AC6.4 | unit | test_ema_tracks_student_only_and_round_trips_through_checkpoint | tests/unit/test_ema.py | green |

## Fixtures and test data
- `tiny_teacher` fixtures (registered as `tiny_vit`): random ViT-like modules (dim 32, patch 16) with the `Teacher` interface. One variant has a text tower for zero-shot tests.
- `tiny_cfg`: the composed config with `model.encoders.image.pretrained=false`, `model.encoders.image.model_name=convnext_atto` (timm, random init), synthetic data at 64×128 and `trainer=cpu`.
- `fake_nuscenes(tmp_path)`: writes `v1.0-mini/{scene,sample,sample_data,sensor,calibrated_sensor}.json` for 3 scenes × 2 samples × 6 cameras plus a few lidar and sweep rows (negatives), with 32×18 JPEGs.
- `mlflow_store(tmp_path)`: `file:` tracking URI.
- HF mocks: `huggingface_hub.errors.GatedRepoError` raised from a patched `from_pretrained`.

## Manual checks
- TC26: the PoC run on the M6. Record epochs, img/s, peak memory and final losses in `status.md`.
- TC53: check the ruleset once after setup, then after any change to repo settings.
- The cloud-GPU CUDA run is a follow-up (spec Q4), using `scripts/cloud_gpu_run.sh`.

## Open questions
- None blocking. AC4.1 for CUDA is checked only with mocks until the cloud-GPU follow-up runs.
