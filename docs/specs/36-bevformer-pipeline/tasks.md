# Tasks: 36 Staged pipeline with BEVFormer v2

Each `## T<n>` is one **sub-issue** with its own branch and one PR, unless noted. The `### T<n>.<m>` items are TDD steps, each green and committable.
Verify every step with `make lint typecheck test`. PRs branch from an up-to-date `main` and merge one at a time, under about 400 changed lines. `[P]` = independent of its siblings, so it can be developed in its own worktree.

**Order:** T1 → T2 → T3 → T4 → T5 → T6 → T7 → T8 → T9 → T10 → T11. Geometry (T2) comes early because it is the biggest risk. T3 depends only on T1.
**Milestones:** after T4, one command chains two training stages. After T6, a BEV detector trains. After T9, it is BEVFormer v2.

**Gate:** the spec, the design and the `scipy` dependency were approved on 2026-12-30.

## T1: Open the contracts (covers AC2.3, AC2.4, AC3.7)
### T1.1 Pin current behaviour
Record the first-step loss of the tiny PoC config as a regression test before touching shared code. Tests: TC26.
### T1.2 Encoder contract
Replace the `TimmImageEncoder` check in `build_model` with a contract check, and add `strides`. Tests: TC16, TC17. Files: `models/encoders.py`, `models/omni.py`, `core/contracts.py`.
### T1.3 Tasks supply targets
`Task.targets()` (D3); `PcaImages` and `evaluate` skip tasks without a teacher. Files: `tasks/base.py`, `tasks/distill.py`, `training/module.py`, `training/callbacks.py`, `eval/evaluate.py`.
### T1.4 List-valued batch keys and the checkpoint monitor
`collate` keeps box lists; `trainer.monitor` defaults to `val/loss`. Files: `data/datamodule.py`, `training/trainer.py`, `utils/device.py`, `configs/trainer/*.yaml`.

## T2 [P]: Multi-view data and geometry (covers AC3.1–AC3.6)
Depends on T1. Two PRs: T2.1–T2.3, then T2.4–T2.6.
### T2.1 Geometry
Quaternions, rigid transforms, projection, and the image resize/crop matrix. Tests: TC20, TC21, TC48. Files: `core/geometry.py`.
### T2.2 Boxes
`Boxes3D`, encoding and decoding, class mapping. Tests: TC28. Files: `core/boxes.py`.
### T2.3 Official split
`val_split: official | last` for both nuScenes datasets. Tests: TC22. Files: `data/nuscenes.py`, `data/nuscenes_splits.json`, `configs/data/*.yaml`.
### T2.4 `nuscenes_multiview`
Before the first full nuScenes run: store the poses and boxes of a split in a few stacked tensors. With tables of trainval size, start-up takes 30 s and peaks at 8 GB per process (review of #53).
Take the yaw from the rotated heading vector, not from a yaw-pitch-roll split (review of #52).
Reuses the table reader. Tests: TC19, TC23, TC24, TC25. Files: `data/nuscenes_multiview.py`, `tests/conftest.py`.
### T2.5 `synthetic_multiview`
Files: `data/synthetic_multiview.py`.
### T2.6 Look at real data
Boxes keep only the yaw, so on slopes a corner can be up to 0.32 m off. That is not a bug (review of #52).
`scripts/draw_boxes.py` overlays boxes on images. Inspect 5 samples and record the result in `status.md`. **Do not start T5 until the overlays are right.**

## T3 [P]: `init` and `freeze` in training (covers AC1.2, AC1.3)
Depends on T1.
### T3.1 Freeze
Module paths, eval mode, no graph for a frozen encoder, optimizer groups. Tests: TC3, TC4, TC5. Files: `models/select.py`, `training/module.py`, `models/omni.py`.
### T3.2 Init from a checkpoint
Tests: TC6. Files: `training/checkpoint.py`, `cli/train.py`, `configs/config.yaml`.

## T4: Pipeline command (covers AC1.1, AC1.4–AC1.8)
Depends on T3. Uses two tiny distillation stages, so it does not wait for the detector. Two PRs: T4.1–T4.2, then T4.3–T4.4.
### T4.1 Config and checks before training
Tests: TC11, TC12, TC13. Files: `pipeline/plan.py`, `configs/pipeline.yaml`.
### T4.1b More checks before training
From the review of #56: `pipeline/settings.py` tries the optimizer, loss weighting, callbacks, trainer, teacher names, cache and data settings of every stage. Checkpoints record the data of the runs they started from (`data_history`), for the split check. Not checked: whether a task logs the metric in `trainer.monitor` (T7.3), and whether a data folder is complete.
### T4.2 Runner
Subprocess per stage; checkpoint hand-over; failure handling. Tests: TC2, TC7, TC10, TC49. Files: `pipeline/runner.py`, `cli/pipeline.py`.
### T4.3 State and resume
Tests: TC8, TC9, TC52. Files: `pipeline/state.py`.
### T4.4 Real two-stage run
Tests: TC1. Adds `make train-pipeline`.

## T5: BEV encoders (covers AC2.1, AC2.2)
Depends on T2. One PR each for T5.1–T5.2, T5.3, T5.4 and T5.5.
First, from the review of #54: in `synthetic_multiview`, cut the box outline at the left and right image borders before taking its height (8% of the patches at the default size are over 1.5 times too tall), and test that labels are filtered together with boxes.
### T5.1 Multi-view path in `OmniModel`
New `Features` fields, registry groups and shape errors. Files: `core/types.py`, `core/registry.py`, `models/omni.py`.
### T5.2 `fpn` neck
Files: `models/neck.py`, `configs/model/`.
### T5.3 `ipm` encoder and the contract suite
From the review of #62: test the encoders at 448x800, where the stride-64 level is wider than the image; the suite also checks the shape of the BEV map against `out_channels` and `bev_size`, and that a neck with `level_strides` returns as many levels.
The simple encoder first: it exercises the geometry without attention. Tests: TC15. Files: `models/bev/base.py`, `models/bev/ipm.py`, `tests/contracts/`.
### T5.4 Deformable attention
Tests: TC29. Files: `models/bev/deformable.py`.
### T5.5 `bevformer_v2` encoder
Spatial cross-attention plus self-attention on the current BEV. Tests: TC15. Files: `models/bev/bevformer.py`.

## T6: Detection head and task (covers AC4.1, AC4.2, AC4.4, AC4.6)
Depends on T5. Adds `scipy` as a direct dependency. One PR each for T6.1–T6.2, T6.3 and T6.4.
The `bevformer_v2` configs set `camera_embedding: true` and `num_cameras` explicitly; for `synthetic_multiview`, `num_cameras` must be its `cameras`.
From the review of #65: with a camera embedding, compare `data.cameras` with the list in the checkpoint; another order would give no error.
From the review of #64: `bevformer_v2_base` needs activation checkpointing per encoder layer (about 13000 of 40000 cells for the rear camera, and six layers).
From the review of #62: the detector must train with DDP although no task may read `summary` or `dense` (freeze or drop the unused neck parameters, or set the strategy).
### T6.1 Matcher
Tests: TC31. Files: `models/detection/matcher.py`, `pyproject.toml`.
### T6.2 `deformable_detr_3d` head
Cast to float32 before `decode_boxes` and `box_corners`: float16 steps are 3 cm at 50 m (review of #52).
Tests: TC27. Files: `models/detection/detr_head.py`.
### T6.3 `detect_3d` task and losses
Tests: TC34. Files: `tasks/detect_3d.py`, `losses/`.
### T6.4 First detector training
Tests: TC37, TC14. Files: `configs/experiment/bevformer_v2.yaml`, `configs/tasks/detect_3d.yaml`.
### T6.5 Check a detector stage before training
From the reviews of #65 and #67. The pipeline must refuse a detector stage that would stop at its first batch: data without cameras or boxes, another number of cameras, or fewer classes than the data has. With a camera embedding, `data.cameras` must be the list in the checkpoint when resuming, or when `bev_encoder` is copied.
Tests: `tests/unit/test_detector_stage.py`. Files: `pipeline/settings.py`, `pipeline/plan.py`.

## T7 [P]: nuScenes metrics (covers AC5.1, AC5.2, AC5.3)
Needs only T2.2 for the metric itself, and T6 for the wiring.
### T7.1 Reference values
`scripts/make_metric_reference.py` runs devkit 1.2.0 in an isolated environment on synthetic boxes.
### T7.2 `nuscenes_detection` metric
Tests: TC40, TC41. Files: `metrics/nuscenes.py`.
### T7.3 Validation and checkpoint selection
Sync validation metrics across GPUs (add up sums and counts over the epoch; a metric that one process does not log makes `sync_dist` hang, review of #67), and reject an unknown `trainer.monitor` before training (review of #49).
Tests: TC39, TC42. Files: `training/module.py`, `configs/experiment/bevformer_v2.yaml`.

## T8: Perspective supervision (covers AC2.5, AC4.2, AC4.3)
Depends on T6.
### T8.1 Targets
Tests: TC33. Files: `models/detection/perspective.py`.
### T8.2 Head, loss and task
Includes the frozen-backbone warning. Tests: TC30, TC32, TC18. Files: `tasks/perspective_3d.py`, `configs/tasks/perspective.yaml`.

## T9: Temporal fusion (covers AC4.5)
Depends on T6.
### T9.1 `warp_concat`
Tests: TC35. Files: `models/bev/temporal.py`.
### T9.2 History in the model
Past frames run without gradients. Tests: TC36, TC15.

## T10: Detector evaluation (covers AC5.4, AC5.5)
Depends on T7.
### T10.1 `cli.eval` for detectors
Metrics, results file, BEV images. Tests: TC43. Files: `eval/detection.py`, `cli/eval.py`, `utils/bev_image.py`.
### T10.2 Reject detector export
Tests: TC44. Files: `cli/export.py`.

## T11: Full pipeline, docs and verification (covers AC6.1, AC6.2 and all others)
Depends on T4, T8, T9 and T10.
### T11.1 Final configs
`pipeline/bevformer_v2.yaml`, the `small` and `base` models, and MPS and CUDA batch sizes. Tests: TC45.
### T11.2 Overfit check
Run this **before** any long training. Tests: TC47.
### T11.3 Both modes on the M6
Tests: TC46, TC51, TC50. Run the official devkit on the results file and compare. Record the frozen and fine-tuned results side by side in `status.md`.
### T11.4 Docs
README and AGENTS.md (commands, contracts, "how to add a component"), and the cloud GPU runbook.

## Coverage check
| AC / NFR | Tasks | Test cases |
|---|---|---|
| AC1.1–AC1.8 | T3, T4 | TC1–TC13 |
| AC2.1–AC2.5 | T1, T5, T6, T8 | TC14–TC18 |
| AC3.1–AC3.7 | T1, T2 | TC19–TC26 |
| AC4.1–AC4.6 | T2, T5, T6, T8, T9 | TC27–TC37 |
| AC5.1–AC5.5 | T7, T10 | TC39–TC44 |
| AC6.1–AC6.2 | T11 | TC45–TC47 |
| NFRs | T2, T4, T11 | TC48–TC52 |
