# Spec 36: BEVFormer v2 pipeline

- **Status:** Approved (2026-12-30, @claudiu-decean)
- **Author:** Claude (agent) · **Approver:** @claudiu-decean · **Date:** 2026-12-30
- **Issue:** https://github.com/claudiu-decean/omni_vision/issues/36
- **PR:** (one PR per sub-issue)

## Problem
The PoC (spec 2) trains a ConvNeXt-Tiny backbone by distillation, but nothing uses that backbone yet. The first use is 3D object detection from the six nuScenes cameras. Doing this by hand means two unrelated training runs, copying checkpoint paths between them, and code changes whenever a model part is replaced. We need one configurable pipeline that trains the backbone, hands it to a BEVFormer v2 detector, and lets us compare a frozen backbone with a fine-tuned one.

## Goals
- One command trains ConvNeXt-Tiny and then BEVFormer v2, driven only by YAML.
- One config value chooses between freezing the trained backbone and fine-tuning it.
- Every model part (image encoder, neck, BEV encoder, temporal fusion, detection head, matcher, metric) can be replaced by another part that respects the same contract, by changing config.
- Detection quality is measured with the nuScenes metrics (mAP, NDS).

## Non-goals
- Matching the published BEVFormer v2 scores, or loading its released checkpoints.
- The paper's two-stage object queries, Group DETR, future (bi-directional) frames, and image- or BEV-space geometric augmentation. They are follow-ups.
- Lidar or radar fusion, tracking, segmentation, planning, and a Waymo loader.
- ONNX or CoreML export of the detector. Backbone export keeps working.
- Loading component code from outside the package. A new part is one registered class plus one YAML file in this repo.

## Users and stories
### S1: Staged pipeline
As an ML engineer, I want to train the backbone and then the detector with one command, so that experiments are reproducible end to end.

**Acceptance criteria**
- AC1.1: Given the pipeline config, when it runs, then the backbone stage trains first and the detector stage second, each in its own run folder. The detector's image encoder starts with exactly the weights of the backbone stage's selected checkpoint.
- AC1.2: Given `stages.detector.freeze=[encoders.image]`, when the detector trains, then the image encoder's weights and buffers do not change, it gets no gradients and stays in eval mode, and the other parts are updated.
- AC1.3: Given `stages.detector.freeze=[]`, when the detector trains, then the image encoder is updated with `optim.backbone_lr`.
- AC1.4: Given `stages.backbone.ckpt=<path>`, when the pipeline runs, then the backbone stage is skipped and that checkpoint is used.
- AC1.5: Given a pipeline that was interrupted, when it is resumed, then finished stages are skipped and the interrupted stage continues from its last checkpoint. If the config of a finished stage has changed, then resuming fails and lists the changes.
- AC1.6: Given a stage that fails, when it exits, then the pipeline exits non-zero, names the stage, and does not start later stages.
- AC1.7: Given a pipeline with an unknown stage reference, a cycle, a module that does not exist, or modules whose shapes differ between stages, when it starts, then it fails before any training and names the config key.
- AC1.8: Given stages that use different validation splits, when the pipeline starts, then it fails before any training, because the backbone would otherwise train on the detector's validation scenes.

### S2: Exchangeable components
As an ML engineer, I want to swap any part of the detector in YAML, so that I can compare architectures without changing the training code.

**Acceptance criteria**
- AC2.1: Given the detector config, when `model.bev_encoder` is switched from `bevformer_v2` to `ipm` (a second, simpler implementation), then training runs with no code change.
- AC2.2: Given all registered components, when the contract test suite runs, then each one passes the shared tests of its group.
- AC2.3: Given a component that breaks its contract, when the model is built, then it fails with the config path and the missing or wrong attribute.
- AC2.4: Given an image encoder other than the timm wrapper, or another timm backbone (for example `resnet18`), when the model is built, then it works in both stages.
- AC2.5: Given `~tasks.perspective`, when the detector trains, then the perspective head and its loss are absent.

### S3: Multi-view data
As an ML engineer, I want synchronized six-camera samples with calibration and 3D boxes, so that a detector can learn in a common 3D frame.

**Acceptance criteria**
- AC3.1: Given nuScenes, when a sample is loaded, then it holds the images of all configured cameras for the current and history frames, one ego-to-image matrix per image, the ego motion to each history frame, and the 3D boxes and labels.
- AC3.2: Given a 3D point with a known pixel position, when it is projected after the image was resized and cropped, then the error is below 0.5 px. Each camera's own timestamp and ego pose are used.
- AC3.3: Given `val_split=official`, when the splits are built, then they equal the official nuScenes splits (mini: 8 train scenes, and `scene-0103` and `scene-0916` for val).
- AC3.4: Given the annotations, when boxes are built, then the ten nuScenes detection classes are kept, other categories are dropped, and velocity is computed as in the official devkit (unknown velocity does not contribute to the loss).
- AC3.5: Given the first keyframe of a scene, when history is requested, then missing frames are marked invalid and never come from another scene.
- AC3.6: Given a nuScenes folder without annotation tables, when the dataset is set up, then it fails with the expected layout.
- AC3.7: Given the existing PoC experiment, when it runs, then its config, batches and losses are unchanged.

### S4: BEVFormer v2 detector
As an ML engineer, I want BEVFormer v2 with perspective supervision, so that the ConvNeXt backbone adapts to 3D detection.

**Acceptance criteria**
- AC4.1: Given a multi-view batch, when the model runs, then it returns class scores and 3D boxes (center, size, yaw, velocity) for each object query and each decoder layer.
- AC4.2: Given both detection tasks, when a step runs, then the total loss is the weighted sum of the BEV loss and the perspective loss, and every component is logged.
- AC4.3: Given a trainable backbone, when the perspective loss is back-propagated, then the image encoder gets gradients. Given a frozen one, then it gets none, and the run logs a warning that perspective supervision cannot adapt it.
- AC4.4: Given a sample without boxes, when the loss is computed, then it is finite.
- AC4.5: Given history frames, when the BEV is fused, then past BEV maps are aligned to the current ego pose and carry no gradients. With no history configured, the model runs on a single frame.
- AC4.6: Given the synthetic multi-view dataset and a tiny model on CPU, when training runs for 50 steps, then the loss at the end is lower than at the start.

### S5: Evaluation
As an ML engineer, I want nuScenes detection metrics, so that I can compare frozen and fine-tuned runs.

**Acceptance criteria**
- AC5.1: Given a validation epoch, when it ends, then mAP, NDS, the five true-positive errors and per-class AP are logged.
- AC5.2: Given the committed reference case, when our metrics are computed, then they match the official nuScenes devkit within 1e-6.
- AC5.3: Given a detector run, then `best.ckpt` is the checkpoint with the highest validation NDS. Backbone runs still use the lowest `val/loss`.
- AC5.4: Given a detector checkpoint, when `cli.eval` runs, then it writes the metrics, a results file in the official nuScenes format, and N bird's-eye-view images of predictions and ground truth.
- AC5.5: Given a detector checkpoint, when `cli.export` runs, then it fails with a message that detector export is not supported yet. (Replaced by spec 81: detectors export.)

### S6: Hardware
As an ML engineer, I want the same pipeline on a Mac and on NVIDIA GPUs.

**Acceptance criteria**
- AC6.1: Given an Apple-silicon Mac with nuScenes-mini, when the pipeline runs with the development config, then both stages complete at least one epoch, frozen and fine-tuned, with no unsupported-operation errors or non-finite values.
- AC6.2: Given the development config, when the detector is trained on 10 samples only, then it reaches mAP ≥ 0.5 on those samples. This shows that the model can learn.

## Non-functional requirements
| Area | Requirement |
|---|---|
| Portability | No custom CUDA kernels: every operation is standard PyTorch and runs on CPU, MPS and CUDA |
| Performance (CI) | The full test suite stays under 5 minutes on `ubuntu-latest` |
| Performance (train) | Time per step and peak memory are recorded on the M6, for the frozen and fine-tuned modes |
| Memory | The development config fits a 32 GB Mac at batch size 1 |
| Numerics | Geometry runs in float32 even under mixed precision; global poses are handled in float64 on the CPU only |
| Security | Stage commands run without a shell; checkpoints load with `weights_only=True`; configs still cannot import code |
| Observability | Per-component losses, metrics, throughput and memory are logged; the pipeline writes a machine-readable state file |

## Constraints and dependencies
- nuScenes-mini is on disk and includes annotations: 323 train and 81 val samples with the official split. It is enough to prove the pipeline, not to judge generalization.
- The default backbone stage needs DINOv3 access, which the owner has since 2026-12-31 (issue #12). Without it, run it with SigLIP2 only (`~tasks.distill_dinov3`).
- `nuscenes-devkit` 1.2.0 requires `numpy<2`, and this repo uses numpy 2.5, so it cannot be a dependency.
- New direct dependency: `scipy` (matching). It is already installed through mlflow. Approved 2026-12-30.

## Open questions
| # | Question | Answer | Owner |
|---|---|---|---|
| Q1 | ~~The request reads "either freeze and train BEVFormer". Is the other option fine-tuning?~~ | Resolved: yes, as in AC1.3 | @claudiu-decean |
| Q2 | ~~Does "train ConvNeXt-Tiny" mean the existing distillation?~~ | Resolved: yes, `experiment=poc_distill`, unchanged except for the split | @claudiu-decean |
| Q3 | ~~Which mode is the default?~~ | Resolved with the spec approval: fine-tune. v2's gain comes from adapting the backbone. Frozen is the faster option on the Mac | @claudiu-decean |
| Q4 | ~~Should the paper's two-stage object queries be included?~~ | Resolved: skipped for now, a follow-up | @claudiu-decean |

## Success metrics
- Both modes run end to end on the M6 with one command and give a side-by-side mAP and NDS.
- Replacing the BEV encoder or the head needs one class and one YAML file.
- Follow-up on a cloud GPU with the full dataset: set an NDS target after the first run. For reference, the released v2 single-frame ResNet-50 model reports NDS 42.6 at a much larger setting (1600×640, 200×200 BEV).
