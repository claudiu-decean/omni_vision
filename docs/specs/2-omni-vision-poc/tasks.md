# Tasks: 2 omni-vision PoC

Each `## T<n>` is one **sub-issue**, with one branch `feat/<issue>-<slug>` and one PR. The `### T<n>.<m>` items are TDD steps, each ending green and committable.
Verify for every step: `make lint typecheck test`. `[P]` = can run in parallel with its sibling, in its own worktree.

## T1: Core registry, types and Hydra config tree (covers AC1.1, AC1.2, AC1.3, AC10.1)
Sub-issue #3.
### T1.1 Dependencies and test markers
Add torch, lightning, hydra-core, omegaconf and timm, plus the pytest markers (`integration`, `network`, `mps`, `slow`; `network` deselected by default). Fix the README badge. Verify: `make setup test`.
### T1.2 Registry
TC3, TC4, TC5. Files: `src/omni_vision/core/registry.py`, `tests/unit/test_registry.py`.
### T1.3 Types and errors
`Batch`, `Features` and the output aliases, plus the error classes. Files: `core/types.py`, `core/errors.py`.
### T1.4 Config tree
TC1 and TC2 against the placeholder groups (`model`, `tasks`, `teachers`, `data`, `trainer`, `logger`, `optim`, `experiment`). Files: `configs/**`, `src/omni_vision/config.py` (with `compose()` helper), `tests/integration/test_config_compose.py`.
### T1.5 Docs
AGENTS.md architecture and config sections.

## T2: Student, neck, adaptor heads, losses, distill tasks, LightningModule, synthetic data (covers AC1.4, AC2.1, AC2.2, AC2.3, AC2.5, AC3.1, AC3.2, AC3.3, AC3.4, AC3.5)
Sub-issue #4. Depends on T1.
### T2.1 Losses and weighting
TC17, TC18. Files: `losses/`.
### T2.2 Image encoder
timm backbone wrapped as the `image` encoder. TC21.
### T2.3 Neck and fusion
FPN-lite neck plus sum fusion. TC9.
### T2.4 Distill task and adaptors
TC20.
### T2.5 OmniModel
Includes the `dummy_lidar` encoder. TC8, TC10, TC11, TC13.
### T2.6 Data and test teachers
Synthetic dataset and datamodule, plus the `tiny_vit` test teacher and the online TeacherProvider. TC15 (tiny teacher part).
### T2.7 Lightning module
`OmniLightningModule` and a minimal `cli/train.py`. TC14, TC16, TC57, TC6, TC7.
### T2.8 Convergence
TC19, the 50-step CPU convergence test.

## T3 [P]: Device and precision layer for CUDA, MPS and CPU (covers AC4.1, AC4.2, AC4.3)
Sub-issue #5. Depends on T2.7.
### T3.1 Device utilities and trainer configs
`utils/device.py` plus `trainer/{cpu,mps,cuda,auto}.yaml`. TC22, TC23, TC24, TC25.
### T3.2 MPS smoke test
TC27, marker `mps`, run locally on the M6.

## T4 [P]: DINOv3 and SigLIP2 teacher wrappers (covers AC3.1, AC10.3)
Sub-issue #6. Depends on T2.6.
### T4.1 Teacher base and errors
`Teacher` base plus `TeacherAccessError` mapping. TC54, TC15.
### T4.2 DINOv3 wrapper
Drops the CLS and register tokens and normalizes with ImageNet statistics. Unit-tested with a tiny random `DINOv3ViTConfig` model.
### T4.3 SigLIP2 wrapper
Uses `interpolate_pos_encoding` and `encode_text`, unit-tested with a tiny random `SiglipConfig`.
### T4.4 Configs and real-model test
Teacher configs with pinned revisions. TC55 (marker `network`).

## T5: nuScenes reader, image-folder dataset, datamodule and Waymo stub (covers AC5.1, AC5.2, AC5.3, AC5.4, AC5.5, AC5.6)
Sub-issue #7. Depends on T2.6.
### T5.1 Transforms
Train and val at 448×256. TC34.
### T5.2 nuScenes reader
`fake_nuscenes` fixture plus the reader. TC28, TC29, TC30, TC31, TC32.
### T5.3 Image folder and Waymo stub
`image_folder` dataset (TC33) and `waymo` stub (TC35).
### T5.4 Download script
`scripts/download_nuscenes_mini.sh`. TC36.

## T6: Experiment tracking and callbacks (covers AC6.1, AC6.2, AC6.3, AC6.4)
Sub-issue #8. Depends on T2.7.
### T6.1 Logger configs and redaction
Logger configs and factory, with config redaction. TC38, TC56.
### T6.2 MLflow tracking and checkpoints
MLflow with git SHA and resolved config; checkpoints (best and last) with resume. TC37, TC39, TC40, TC41.
### T6.3 Callbacks
EMA, PCA image and throughput/memory callbacks. TC58.

## T7 [P]: Evaluation CLI: teacher agreement, zero-shot, PCA (covers AC7.1, AC7.2, AC7.3, AC2.4)
Sub-issue #9. Depends on T4 and T6.
### T7.1 Teacher-agreement metrics
Metrics module plus `cli/eval.py`. TC42.
### T7.2 Zero-shot
Prompt YAML and zero-shot inference. TC12, TC43.
### T7.3 PCA visualisation
TC44.

## T8 [P]: Export CLI for ONNX and CoreML with a parity check (covers AC8.1, AC8.2, AC8.3)
Sub-issue #10. Depends on T6.
### T8.1 ONNX export
Export wrapper (student, neck and heads) plus ONNX. TC45, TC48.
### T8.2 CoreML export
CoreML mlprogram export. TC46, TC47. Add the `export` extra.

## T9: Offline teacher-feature cache (covers AC9.1, AC9.2, AC9.3)
Sub-issue #11. Depends on T4 and T5.
### T9.1 Cache writer
`cli/cache_teachers.py`, writing shards and the manifest. TC49.
### T9.2 Offline provider
Offline `TeacherProvider` with guards. TC50, TC51.

## T10: PoC experiment, run docs and cloud-GPU runbook (covers AC4.4, AC10.2)
Sub-issue #12. Depends on all of the above.
### T10.1 PoC experiment config
`experiment/poc_distill.yaml` and `make train-poc` / `make eval` / `make export`.
### T10.2 Docs and runbook
README (quickstart, data and model licences), AGENTS.md commands, `scripts/cloud_gpu_run.sh` and `docs/runbooks/cloud-gpu.md`.
### T10.3 End-to-end verification
Verify all ACs end to end: TC26 (the real PoC run on the M6), TC53 and TC59. Record the evidence in `status.md` and tick the epic checklist.
