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

## Remaining work (revision 2, 2026-12-30)
See design.md, "Revision 2". Every step ends green: `make lint typecheck test`. Each PR branches from an up-to-date `main` and merges before the next starts (D9). Sub-issues over ~400 lines ship as 2–3 sequential PRs; the last says `Closes #n`.

**Order (riskiest first after the quick unblocker):** T3 → T4 → T8 → T5 → T6 → T9 → T7 → T10. T3, T4, T5, T6 and T8 depend only on T2 and are tagged `[P]`; T9 needs T4 and T5; T7 needs T4 and T6.

**Approvals:** the new dependencies were approved with revision 2. Revision 3 (D10–D16) was approved on 2026-12-30, with option A for D15.

**Revision 3 status:** T3 is done (#23). Next is T4. The owner should request DINOv3 access and download nuScenes-mini now, because T10.3 needs both.

## T3 [P]: Device and precision layer for CUDA, MPS and CPU (covers AC4.1, AC4.2, AC4.3)
Sub-issue #5. Depends on T2. One PR.
### T3.1 Device resolution
`resolve_device(trainer_cfg)` per D2; `AcceleratorUnavailableError` before any model is built. Availability is mocked through `torch.cuda.is_available` and `torch.backends.mps.is_available`.
- Tests: TC22, TC23, TC24, TC25
- Files: `src/omni_vision/utils/device.py`, `tests/unit/test_device.py`
### T3.2 Wire into training
`build_trainer` uses `resolve_device` (drops the `precision: auto` workaround), applies `env`, sets `data.batch_size` from `trainer.batch_size` when the experiment asks, and applies `compile`. `cli.train` resolves the device before building the module.
- Tests: TC22–TC25 through `build_trainer`; TC6, TC7, TC19 stay green
- Files: `training/trainer.py`, `cli/train.py`, `configs/trainer/*.yaml`
### T3.3 MPS smoke test
A 5-step train on MPS (marker `mps`, skipped elsewhere). It logs which ops fell back to CPU.
- Tests: TC27 (run locally on the M6; evidence in the PR)
- Files: `tests/integration/test_mps_smoke.py`
- Done: CI green; TC27 output pasted in the PR description

## T4 [P]: DINOv3 and SigLIP2 teacher wrappers (covers AC3.1, AC10.3)
Sub-issue #6. Depends on T2. Adds `transformers>=5,<6` (D16). Two PRs (T4.1–T4.2, then T4.3–T4.4).
### T4.1 Access errors
`load_hf(model_cls, model_id, revision)` with `trust_remote_code=False`; maps gated, 401 and offline errors to `TeacherAccessError` with the licence URL and `export HF_TOKEN=…`.
- Tests: TC54 (mocked `GatedRepoError`)
- Files: `teachers/hf.py`, `tests/unit/test_teachers.py`
### T4.2 DINOv3 wrapper
`dinov3` teacher: ImageNet normalization; summary = CLS; dense = patch tokens after the 4 register tokens, reshaped to `[B,768,H/16,W/16]`. Tested with a tiny random `DINOv3ViTConfig` model.
- Tests: new unit tests for shapes and token slicing; TC15 for the new class
- Files: `teachers/dinov3.py`, `components.py`, `tests/unit/test_teacher_dinov3.py`
### T4.3 SigLIP2 wrapper
`siglip2` teacher: mean/std 0.5, `interpolate_pos_encoding=True`; summary = pooled MAP-head embedding; dense = vision `last_hidden_state` reshaped; `encode_text(prompts) -> [P,768]`, available only with `load_text: true` (D14). Tested with a tiny random `SiglipConfig`.
- Tests: new unit tests for shapes, interpolation at 448×256, `encode_text`; TC15
- Files: `teachers/siglip2.py`, `components.py`, `tests/unit/test_teacher_siglip2.py`
### T4.4 Pinned configs and real-model test
Pin `revision` to commit hashes in `configs/teachers/{dinov3_vitb16,siglip2_base}.yaml`. Heads on 2026-12-30: DINOv3 `5931719e67bbdb9737e363e781fb0c67687896bc`, SigLIP2 `3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab`.
- Tests: TC61 (each revision is 40 hex characters); TC55 (marker `network`; run locally with `HF_TOKEN`, evidence in the PR)
- Files: `configs/teachers/*.yaml`, `tests/integration/test_real_teachers.py`

## T8 [P]: Export CLI for ONNX and CoreML with a parity check (covers AC8.1, AC8.2, AC8.3)
Sub-issue #10. Depends on T2. Adds the `export` extra (D16). Two PRs (T8.0–T8.2, then T8.3).
### T8.0 Teacher dimensions and student loader
Store `teacher_dims` in the checkpoint (D10) and add `load_student` (D11), without EMA until T6.3.
- Tests: TC41, TC62
- Files: `training/checkpoint.py`, `training/module.py`, `tests/unit/test_checkpoint.py`
### T8.1 Export wrapper
`ExportWrapper` plus `torch.export.export` on a `convnext_atto` student (D4). The revision 3 spike already showed that every op converts.
- Tests: TC48 (graph has no teacher parameters)
- Files: `src/omni_vision/export/wrapper.py`, `tests/integration/test_export.py`
### T8.2 ONNX and the CLI
`cli/export.py ckpt=… format=onnx`: uses `load_student`, exports opset ≥ 17 with `dynamo=True`, then checks onnxruntime parity at atol 1e-3. Add the `export` extra to `pyproject.toml` and `make setup`.
- Tests: TC45
- Files: `cli/export.py`, `export/onnx.py`, `pyproject.toml`, `Makefile`
### T8.3 CoreML
`format=coreml` on macOS: `coremltools.convert` of the exported program as an mlprogram, with `precision=fp16|fp32` and the D15 option A tolerances: 2% relative for fp16, 1e-2 absolute for fp32. Elsewhere a clear `RuntimeError`.
- Tests: TC46 (`skipif not darwin`, run locally), TC47
- Files: `export/coreml.py`, `tests/unit/test_export.py`

## T5 [P]: nuScenes reader, image-folder dataset, datamodule and Waymo stub (covers AC5.1–AC5.6)
Sub-issue #7. Depends on T2. No new dependencies. Two PRs (T5.1–T5.2, then T5.3–T5.4).
### T5.1 Transforms
Train: random resized crop to 448×256 (scale 0.6–1, ratio ≈1.75) plus horizontal flip; val: resize and center crop. Workers seeded through `seed_everything(workers=True)`.
- Tests: TC34
- Files: `data/transforms.py`, `tests/unit/test_transforms.py`
### T5.2 nuScenes reader
`fake_nuscenes(tmp_path)` fixture (3 scenes × 2 samples × 6 cameras, plus lidar and sweep rows as negatives) and the `nuscenes` dataset: keyframes only, camera filter, scene-disjoint val split, `meta` fields, `DatasetNotFoundError` with the expected tree and the download script.
- Tests: TC28, TC29, TC30, TC31, TC32
- Files: `data/nuscenes.py`, `components.py`, `tests/conftest.py`, `tests/integration/test_nuscenes.py`
### T5.3 Image folder and Waymo stub
- Tests: TC33, TC35
- Files: `data/image_folder.py`, `data/waymo.py`, `data/base.py` (`DatasetAdapter` protocol), `components.py`
### T5.4 Download script
`scripts/download_nuscenes_mini.sh`: without credentials, prints the registration and manual-download steps and exits non-zero; never embeds credentials.
- Tests: TC36 (runs the script with `bash` in a subprocess)

## T6 [P]: Experiment tracking, checkpoints and run guards (covers AC6.1–AC6.4, NFR security and observability)
Sub-issue #8. Depends on T2. Adds `mlflow` and the `wandb` extra. Two PRs (T6.1–T6.2, then T6.3–T6.4).
### T6.1 Logger factory and redaction
Move `build_logger` to `training/loggers.py` (D1): `none`, `mlflow`, `wandb` (offline without a key). `redact(cfg)` per D5 and D13, including URL credentials and the hparams Lightning would otherwise log.
- Tests: TC38, TC56, TC39
- Files: `training/loggers.py`, `training/trainer.py`, `tests/unit/test_loggers.py`
### T6.2 MLflow run contents and checkpoints
Log the redacted resolved config, git SHA and versions; `ModelCheckpoint` best (on `val/loss`) and last; `ckpt_path=` resume.
- Tests: TC37 (local file or SQLite store in `tmp_path`), TC40
- Files: `training/loggers.py`, `cli/train.py`, `tests/integration/test_tracking.py`
### T6.3 EMA of the student
Callback per D12 (configurable, used by `experiment/poc_distill`); `load_student` learns `weights=ema`.
- Tests: TC63
- Files: `training/ema.py`, `training/checkpoint.py`, `tests/unit/test_ema.py`
### T6.4 PCA images and run guards
PCA image callback (D6), non-finite-loss guard (D8).
- Tests: TC58 (throughput and memory logged), TC60 (non-finite loss stops the run with a message), the PCA part of TC37
- Files: `training/callbacks.py`, `training/module.py`, `tests/unit/test_callbacks.py`

## T9: Offline teacher-feature cache (covers AC9.1, AC9.2, AC9.3)
Sub-issue #11. Depends on T4 and T5. One PR per step if the total exceeds 400 lines.
### T9.1 Cache writer
`cli/cache_teachers.py data=… out=…`: runs the active teachers on the val-style transform and writes fp16 safetensors shards plus `manifest.json` (D7), which also records each teacher's `embed_dim` (D10) and resolved revision. Covers both splits and prints a size estimate first.
- Tests: TC49
- Files: `cache/writer.py`, `cli/cache_teachers.py`, `tests/integration/test_teacher_cache.py`
### T9.2 Offline reader and guards
The datamodule joins cached targets into the batch; offline mode builds no teacher and takes dimensions from the manifest (D10); manifest mismatch or `data.augment=true` raises `TeacherCacheMismatchError` listing the differing keys.
- Tests: TC50, TC51
- Files: `cache/reader.py`, `data/datamodule.py`, `training/module.py`, `teachers/base.py`

## T7: Evaluation CLI: teacher agreement, zero-shot, PCA (covers AC7.1, AC7.2, AC7.3, AC2.4)
Sub-issue #9. Depends on T4 (SigLIP2 text tower) and T6 (tracker). One or two PRs.
### T7.1 Agreement metrics and the CLI
`cli/eval.py ckpt=…`: loads through `load_student` (D11), then reports per-teacher mean summary and dense cosine similarity on the val split, to `eval.json` and the tracker.
- Tests: TC42
- Files: `eval/metrics.py`, `cli/eval.py`, `tests/integration/test_eval_cli.py`
### T7.2 Zero-shot
`configs/eval/prompts_driving.yaml`; student zero-shot through its `distill_siglip2` summary adaptor against `encode_text`, with label and score per image (AC2.4) and top-1 agreement with the teacher (AC7.2). Test teacher: `tiny_vit` variant with a text tower.
- Tests: TC12, TC43
- Files: `eval/zero_shot.py`, `teachers/tiny.py`, `configs/eval/*.yaml`
### T7.3 PCA images
N configurable samples, student vs. teacher, reusing the D6 helper.
- Tests: TC44

## T10: PoC experiment, docs and end-to-end verification (covers AC4.4, AC10.2, NFR perf-CI)
Sub-issue #12. Depends on all of the above.
### T10.1 PoC experiment and make targets
`experiment/poc_distill.yaml` final values (448×256, batch from the trainer config, 20 epochs, EMA); `make train-poc`, `make eval`, `make export`.
- Files: `configs/experiment/poc_distill.yaml`, `Makefile`
### T10.2 Docs and runbook
README: quickstart, data and model licences and gating (NFR licensing), and secrets through the environment only (D13). AGENTS.md: commands and the `components` rule. `scripts/cloud_gpu_run.sh` and `docs/runbooks/cloud-gpu.md`, which states the minimum NVIDIA driver for `TORCH=cu132` (#12 comment; look it up in NVIDIA's CUDA 13.2 release notes).
### T10.3 Verify all ACs end to end
**Needs the owner first:** DINOv3 access with `HF_TOKEN`, and nuScenes-mini on disk. Without both, #12 and #2 stay open.
TC26 (real PoC run on the M6, ≥1 epoch on nuScenes-mini: record epochs, img/s, peak memory, final losses), TC53 (ruleset check), TC59 (CI test job < 5 min). Record evidence in `status.md`, tick the epic checklist, and close #2.

## Outside the epic: #13 Pillow CVE
Blocked upstream: no fixed Pillow release exists. Re-check at T10. When one ships, run `uv lock --upgrade-package pillow`, drop `AUDIT_IGNORE` from the Makefile and confirm `make audit` passes.

## Coverage check (remaining)
| AC / NFR | Tasks | Test cases |
|---|---|---|
| AC2.4 | T7.2 | TC12 |
| AC4.1–AC4.3 | T3.1, T3.2 | TC22–TC25 |
| AC4.4 | T3.3, T10.3 | TC27, TC26 |
| AC5.1–AC5.6 | T5.1–T5.4 | TC28–TC36 |
| AC6.1–AC6.4 | T6.1–T6.4, T8.0 | TC37–TC41, TC63 |
| AC7.1–AC7.3 | T7.1–T7.3 | TC42–TC44 |
| AC8.1–AC8.3 | T8.0–T8.3 | TC45–TC48, TC62 |
| AC9.1–AC9.3 | T9.1, T9.2 | TC49–TC51 |
| AC10.2 | T10.3 | TC53 |
| AC10.3 | T4.1, T4.4 | TC54, TC55, TC61 |
| NFR security | T6.1 | TC56 |
| NFR observability | T6.4 | TC58, TC60 |
| NFR perf-CI | T10.3 | TC59 |

Every non-green test case in test-plan.md is owned above. No orphan tasks: T10.1 and T10.2 serve AC4.4 and the licensing NFR.
