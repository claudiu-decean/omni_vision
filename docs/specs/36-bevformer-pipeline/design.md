# Design 36: Staged pipeline with BEVFormer v2

- **Spec:** ./spec.md · **Status:** Approved (2026-12-30, @claudiu-decean) · **Date:** 2026-12-30
- **ADRs:** [0005 BEVFormer v2 in plain PyTorch](../../adr/0005-bevformer-v2-in-repo.md) · [0006 Staged training pipeline](../../adr/0006-staged-training-pipeline.md)

## Context
Stage 1 (ConvNeXt-Tiny distillation) exists. This design adds the detector, the chain between the two, and real exchangeability. The code at 075947f blocks that in these places:

| Today | Effect | Change |
|---|---|---|
| `build_model` requires `isinstance(image, TimmImageEncoder)` | The image encoder cannot be exchanged | Check a contract (`channels`, `strides`) instead of a class |
| `compute_losses` raises when a task has no `teacher` | Only distillation tasks can train | The task supplies its own target (D3) |
| `PcaImages`, `evaluate` and `ExportWrapper` assume teacher outputs | They crash on a detection task | Skip or reject tasks that are not distillation tasks |
| `collate` stacks every key except `meta` | Samples with different box counts fail | A named set of list-valued keys |
| `ModelCheckpoint` always monitors `val/loss` | Cannot select on NDS | `trainer.monitor` and `trainer.monitor_mode`, removed before Lightning sees them |
| The nuScenes dataset yields single images without calibration | No 3D geometry | A new `nuscenes_multiview` dataset |
| `val_scenes: 2` picks the last two scenes by name, both at night | Stage 1 would train on the official val scenes | `val_split: official`, used by both stages |

## What the checks showed
Run on 2026-12-30 on the Apple M6 (32 GB, torch 2.16).

| Question | Result |
|---|---|
| Does deformable sampling with `grid_sample` work on MPS? | Yes. Output error against CPU 1.7e-6, relative gradient error 1e-5, no CPU fallback |
| Can it be exported later? | Yes. ONNX error 1.6e-6 |
| Can `nuscenes-devkit` be a dependency? | No: 1.2.0 requires `numpy<2`. Its metric code runs in an isolated `uv run` on synthetic boxes, without the dataset |
| Can an experiment file replace the distillation tasks? | Yes, with `override /tasks@tasks.<name>: null` placed after the added tasks |
| Does the annotation data exist locally? | Yes: 18,538 boxes in nuScenes-mini. There is no CAN bus data, so ego motion comes from `ego_pose` |

Rough cost of one step (one sample, 6 cameras at 800×448, 50×50 BEV, 3 sampling layers):

| Mode | Current frame only | With 2 history frames | Memory |
|---|---|---|---|
| Frozen backbone | 0.25 s | 0.65 s | 2.3 GB |
| Fine-tuned | 2.05 s | 2.45 s | 6.7 GB |

These are lower bounds: they leave out the decoder, the perspective head, the optimizer and data loading. For 24 epochs on mini (7,752 steps) they give at least 0.5–1.4 h frozen and 4.4–5.3 h fine-tuned.

## BEVFormer v2: what we take
Sources: the paper (arXiv 2211.10439) and the released code and configs. They differ in places, and some paper details (appendix) could only be read as a summary, so those are marked.

| Part of v2 | Paper / released code | Here |
|---|---|---|
| Perspective supervision: an FCOS3D-style head on the image features, with its loss added to the BEV loss at weight 1 | Both | **Included**, as the task `perspective` |
| BEV encoder: spatial cross-attention into the cameras, self-attention on the current BEV | Both | **Included** |
| Temporal fusion: warp past BEV maps to the current frame, concatenate, residual blocks; history without gradients | Paper; no warp was found in the released files we read | **Included, with the warp** |
| Two-stage object queries from perspective detections | Paper only. The released configs and detector code do not use them | Skipped for now (owner's decision), a follow-up |
| Group DETR, future frames, geometric augmentation | Both, as add-ons | Follow-up |

**Freezing works against the main idea of v2.** Perspective supervision exists to send gradients into the image backbone. In the paper it raises ResNet-50 from 0.400 to 0.428 NDS (48 epochs, no temporal fusion). With a frozen backbone, those gradients reach only the neck. Both modes are supported, the run logs a warning when they are combined, and fine-tuning is the default.

The paper's backbones start from COCO detection checkpoints. ConvNeXt with distilled weights is untested there, so its gain here is unknown until we measure it.

## Options considered
| Option | Summary | Pros | Cons | Risk | Effort |
|---|---|---|---|---|---|
| **A** | Extend `OmniModel` with an optional BEV encoder; detectors are tasks | One training loop, loader, EMA and checkpoint format; v2's loss is the existing task sum | `OmniModel.features` gains a multi-view path | Low | M |
| B | Separate detector model and Lightning module | No change to existing classes | Duplicates training, checkpoint and eval code; parts are exchangeable only within the detector | Med | L |
| C | MMDetection3D with the reference code | Reference behaviour | Custom CUDA kernels, no MPS, Python configs; rejected in ADR-0002 | High | L |

**Decision: A.** For the chain, see ADR-0006: each stage is an ordinary training run in its own process.

## Architecture
```mermaid
flowchart LR
  subgraph P[cli.pipeline]
    S1[stage backbone<br/>experiment=poc_distill] -->|best.ckpt| S2[stage detector<br/>experiment=bevformer_v2]
    S1 & S2 --> ST[(pipeline.json)]
  end
  subgraph M[OmniModel in the detector stage]
    IMG[image B,T,N,3,H,W] --> ENC[image encoder<br/>ConvNeXt-T, frozen or trained]
    ENC --> NECK[neck fpn<br/>levels at strides 8 to 64]
    NECK --> PERS[task perspective<br/>FCOS3D-style head]
    NECK --> BEV[bev_encoder<br/>bevformer_v2 or ipm]
    GEO[ego2img] --> BEV
    BEV --> TMP[temporal<br/>warp, concat, residual]
    EGO[ego motion] --> TMP
    TMP --> DET[task detect_3d<br/>head, matcher, metric]
  end
```

## Interfaces
### Contracts for exchangeable parts
Each group has a base class that states the contract. `build_model` checks the declared attributes and raises `ConfigError` with the config path (AC2.3). `tests/contracts/` runs the same tests on every registered component (AC2.2).

| Group | Contract | Implementations |
|---|---|---|
| `modality` (image) | `channels: list[int]`, `strides: list[int]`; `[M,3,H,W]` → list of maps | `timm_image` |
| `neck` | built with `in_channels`; list of maps → `Features` | `fpn_lite`, **`fpn`** |
| `bev_encoder` (new) | `BevEncoder` below | **`bevformer_v2`**, **`ipm`** |
| `temporal` (new) | `TemporalFusion` below | **`warp_concat`** |
| `head` | `DetectionHead` below | **`deformable_detr_3d`** |
| `matcher` (new) | `(scores, boxes, gt_labels, gt_boxes)` → matched index pairs for one sample | **`hungarian_3d`** |
| `metric` (new) | `torchmetrics.Metric`: `update(detections, targets)`, `compute() -> dict[str, Tensor]` | **`nuscenes_detection`** |
| `task`, `dataset` | existing, with D3 | **`detect_3d`**, **`perspective_3d`**, **`nuscenes_multiview`**, **`synthetic_multiview`** |

`ipm` samples the image features at fixed 3D points and averages them, without attention. It is a useful baseline and shows that the contract is not shaped around one implementation.

```python
@dataclass
class ViewGeometry:
    ego2img: Tensor     # [B,N,4,4] ego frame at the reference time -> pixels of the network input
    focal: Tensor       # [B,N] in input pixels
    image_size: tuple[int, int]

@dataclass
class Features:         # new fields; the existing ones are unchanged
    levels: list[Tensor]          # FPN maps [B*N,C,h,w]
    views: ViewGeometry | None
    bev: Tensor | None            # [B,C,Hb,Wb]

class BevEncoder(nn.Module):
    out_channels: int; bev_size: tuple[int, int]; pc_range: tuple[float, ...]
    def forward(self, levels: list[Tensor], views: ViewGeometry) -> Tensor        # [B,C,Hb,Wb]

class TemporalFusion(nn.Module):    # built with in_channels, pc_range and history (the frame offsets)
    out_channels: int
    def forward(self, bev: Tensor, history: Tensor, ego_motion: Tensor, valid: Tensor) -> Tensor

class DetectionHead(nn.Module):
    def forward(self, bev: Tensor) -> dict[str, Tensor]
    # "logits" [L,B,Q,10], "boxes" [L,B,Q,10]: x, y, z, log w, log l, log h, sin, cos, vx, vy
```

### D1. Reference frame
All 3D quantities use the **ego frame at the lidar keyframe time**: x forward, y left, z up, origin on the ground at the rear axle. The reference code uses the lidar frame, but the nuScenes metric measures its class ranges from the ego vehicle, and this needs no lidar calibration. The range is `[-51.2, -51.2, -3.0, 51.2, 51.2, 5.0]` m.

Each camera fires at its own time, so `ego2img = crop·scale · K · cam←ego(t_cam) · ego(t_cam)←global · global←ego(t_ref)`. The dataset computes this in float64 and stores float32. Global coordinates are about 1 km from the origin, and MPS has no float64, so they never reach the GPU.

### D2. Batch
| Key | Shape |
|---|---|
| `image` | `[B,T,N,3,H,W]`, the current frame last. Single-image datasets keep `[B,3,H,W]` |
| `ego2img` | `[B,T,N,4,4]` |
| `ego_motion`, `history_valid` | `[B,T-1,4,4]`, `[B,T-1]` |
| `boxes_3d`, `labels_3d` | lists of `[M,9]` and `[M]` |
| `meta` | sample and scene tokens, and the reference ego pose for the results file |

The model fails with a clear error if a BEV encoder gets `[B,3,H,W]`, or the reverse. Geometric augmentation is off in this dataset; photometric jitter is available.

### D3. Tasks supply their own targets
```python
class Task(nn.Module):
    def targets(self, batch: Batch, teachers: Mapping[str, TeacherOutput]) -> Any   # default: teachers[self.teacher]
    epoch_metric: Metric | None                                                    # e.g. nuscenes_detection
    def update_epoch_metric(self, out: TaskOutput, batch: Batch) -> None
```
`compute_losses` calls `task.targets(...)` and no longer requires a teacher. The weighted sum gives `λ_bev·L_bev + λ_pers·L_pers` through the task weights (AC4.2).

### D4. Detection losses
- `detect_3d`: focal loss (weight 2.0) and L1 box loss (0.25) at each decoder layer, after one-to-one Hungarian matching with the same costs. Unknown velocities are masked. With no boxes, the loss is divided by at least 1 (AC4.4).
- `perspective_3d`: per FPN location, class, center-ness, center offset, depth, size, rotation and velocity. Targets come from the 3D boxes projected into each camera, so no 2D labels are needed. Predicted depth is scaled by the focal length, because the nuScenes cameras differ. Rotation and velocity are relative to the ray from the camera to the box, because an image does not show where its camera points.

The BEV loss weights are those of the BEVFormer-tiny config. The v2 configs use smooth L1 at 0.75 instead; both are config values.

### D5. `init` and `freeze` in `cli.train`
```yaml
init: {ckpt: null, weights: auto, modules: [encoders.image]}   # auto: EMA weights if present
freeze: []                                                      # e.g. [encoders.image]
```
- `init` loads only the named modules, strictly, and starts a new optimizer. It cannot be combined with `ckpt_path` (resume) in a fresh stage.
- `freeze` turns off gradients **and** holds the module in eval mode when `train()` is called. Without that, drop-path (0.1 in stage 1) would stay random, and backbones with batch norm would change their statistics.
- A frozen encoder records no graph, because neither its weights nor the images need gradients; this gives the memory saving measured above. There is no explicit `no_grad`: around a frozen neck it would cut off the encoder's gradients. Frozen parameters are left out of the optimizer.

Only `encoders.image` is transferred by default. The stage 1 neck (`fpn_lite`) has one level, while BEVFormer v2 needs several, so the detector trains its own `fpn` neck.

### D6. Pipeline config
```yaml
# configs/pipeline/bevformer_v2.yaml, chosen with pipeline=bevformer_v2
common: []                      # overrides for every stage, e.g. [trainer=mps, logger=none]
stages:
  backbone:
    overrides: [experiment=poc_distill, data.val_split=official]
    ckpt: null                  # an existing checkpoint skips this stage
  detector:
    overrides: [experiment=bevformer_v2, data.val_split=official]
    init: {from: backbone, ckpt: best, weights: auto, modules: [encoders.image]}
    freeze: []                  # [encoders.image] freezes the backbone
```
```bash
make train-pipeline                                                    # fine-tune
make train-pipeline ARGS="stages.detector.freeze=[encoders.image]"     # freeze
make train-pipeline ARGS="stages.backbone.ckpt=<path>"                 # reuse a backbone
make train-pipeline ARGS="resume=<pipeline run dir>"
```
Before training, the pipeline composes and validates every stage, checks that references form a chain, checks along the chain that no stage trained on data that a later one validates on (AC1.8, by scene name for nuScenes), and builds the transferred modules without pretrained weights to compare their shapes (AC1.7). For example, two train scenes of mini are val scenes of trainval, so a backbone trained on mini cannot start a detector on trainval. Finding such a mistake after hours of stage 1 would be costly.

`pipeline.json` is replaced atomically after each change. For each stage it holds the status, config, folder, and checkpoint paths and hashes. The config, without secrets, is stored instead of a hash, so that a resume can list what changed. The command is not stored; its overrides are in `<stage>/.hydra`. A lock, which the stages inherit, keeps a second pipeline out of the folder, also while a stage is still training after its pipeline was killed. Resuming uses the overrides of the first run plus those of each accepted resume, from `pipeline_overrides.yaml`. Hydra's own copy does not work for this, because a refused start in the same folder replaces it; changing a stage also needs `pipeline=<name>`.

Stages run in their own session, so that stopping reaches every process of a stage. Ctrl-Z therefore suspends only the pipeline, while the stage keeps training. In a script's background job (`cmd &` in `sh`), SIGINT is ignored, and `kill` takes about 30 s.

### D7. Model sizes
| Config | Image | BEV grid | Encoder / decoder layers | Queries | History | For |
|---|---|---|---|---|---|---|
| `bevformer_v2_small` | 800×448 | 50×50 (2.05 m) | 3 / 6 | 300 | 1 frame | M6, nuScenes-mini |
| `bevformer_v2_base` | 1600×640 | 200×200 (0.51 m) | 6 / 6 | 900 | 1 frame | Cloud GPU. The released ResNet-50 models use 24 GB with one frame and 39 GB with two (the latter with Group DETR) |

History is a list of keyframe offsets (`history: [-1]`). Keyframes are 0.5 s apart. The paper gains from a longer interval, which can be set as, for example, `[-4]`.

## Data model
- Boxes: the ten detection classes, mapped from the nuScenes categories. Boxes without lidar or radar points are kept out of training and evaluation, as in the official evaluation.
- Official split: scene names ship as a small package file taken from the devkit (Apache-2.0, credited in the file). The PoC default `val_split: last` is unchanged (AC3.7).
- Checkpoints: the same format. `load_student` works for both, because the model is rebuilt from its config.
- There are no migrations. New `Features` fields have defaults, so existing checkpoints load.

## Error handling and edge cases
| Case | Behaviour |
|---|---|
| A component breaks its contract | `ConfigError` with the config path and the attribute (AC2.3) |
| A name in `init.modules` or `freeze` does not exist | `ConfigError` listing the available modules |
| Shapes differ between stages | `ConfigError` before stage 1 starts (AC1.7) |
| The data does not fit the detector (no cameras or boxes, other numbers of classes or cameras) | `ConfigError` before stage 1 starts: the stage runs once on its first training sample |
| A camera embedding is copied or resumed with other `data.cameras`, or in another order | `ConfigError` |
| Resume with a changed config for a finished stage | `ConfigError` listing the differing keys (AC1.5) |
| Point behind a camera or outside the image | Masked out of the attention; a BEV cell that no camera sees keeps its query |
| Start of a scene, or a cell that the earlier BEV does not cover | The current BEV fills the slot (AC3.5) |
| Resume with other tasks or without the earlier frames | `ConfigError` naming what differs and how to resume |
| Frozen encoder with a perspective task | Warning (AC4.3) |
| Non-finite matching cost | `FloatingPointError` from the existing guard, instead of a scipy error |
| Resume with another `init` for a stage that has started | `ConfigError`; other changes to it give a warning |
| Ctrl-C, `kill`, closed terminal | Every process of the stage is stopped, and the stage is marked interrupted |

## Security
- Stage commands are argument lists run without a shell, so override values cannot inject commands. Values are quoted for Hydra.
- Checkpoints from other stages load with `weights_only=True`. `_target_` keys stay forbidden.
- Configs in `pipeline.json` pass through `redact`, and commands are neither stored nor logged. Overrides are stored as given, by Hydra and in `pipeline_overrides.yaml`, so secrets belong in the environment.
- STRIDE: inputs are local files and configs. A tampered checkpoint is limited by `weights_only`; an accidental swap between stages is caught by the stored hash.
- nuScenes data and derived images stay out of the repo. The committed metric reference uses synthetic boxes.
- Metric: the data has no attributes (such as "parked"), so mAAE is always 1 and our NDS is at most 0.9. An official submission needs attributes. Boxes in bicycle racks are not left out, unlike in the benchmark.

## Observability
- Each task's loss components, plus mAP, NDS, the five error terms and per-class AP on each validation epoch.
- BEV images of predictions and ground truth for N validation samples, drawn with Pillow (no plotting dependency).
- The pipeline logs the start, end, duration and folder of each stage. All runs of one pipeline share a tag in the tracker.

## Test approach
Details are in test-plan.md.

| Acceptance criteria | Level | Notes |
|---|---|---|
| AC1.1–AC1.8 | unit + integration | Fake stage runner for ordering, failure and resume; one real two-stage run with tiny models |
| AC2.1–AC2.5 | contract + unit | Parameterized over the registry |
| AC3.1–AC3.7 | integration | The fake nuScenes tree, extended with poses, intrinsics and boxes |
| AC4.1–AC4.6 | unit + integration | Known-answer geometry; gradient flow; loss decrease on synthetic data |
| AC5.1–AC5.5 | unit + integration | Reference values from the isolated devkit |
| AC6.1–AC6.2 | e2e (manual) | On the M6, with evidence in status.md |

`synthetic_multiview` draws each box as a colored patch at its projected position, so the detector has something real to learn, without data or network access.

## Rollout and rollback
- One squash-merged PR per step, each revertible. The first PR changes shared code without changing behaviour, and the PoC tests guard it.
- Existing commands and defaults do not change. The detector is reached only through `experiment=bevformer_v2` or `cli.pipeline`.
- New dependency: `scipy` as a direct dependency, for `linear_sum_assignment` (BSD-3-Clause). It is already in `uv.lock` through mlflow, so nothing new is installed.

## Risks and open questions
| Risk | Mitigation |
|---|---|
| **A geometry bug that trains but gives poor results.** This is the most likely serious failure | Known-answer projection tests, and overlays of real boxes on real images checked by eye before any model code |
| Mini is too small to judge quality (323 train samples) | The overfit test (AC6.2) shows that the model learns; no generalization claims on mini |
| Fine-tuning on the M6 is slow | The frozen mode, the small config, and reusing a stage 1 checkpoint |
| The base config may exceed 24 GB | Measure first; smaller BEV grid or one frame |
| DINOv3 access is pending | A SigLIP2-only backbone stage |
