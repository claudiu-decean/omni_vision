# Design 2: omni-vision PoC

- **Spec:** ./spec.md · **Status:** Approved (2026-12-30, @claudiu-decean) · **Date:** 2026-12-30
- **ADRs:** [0002 Hydra + Lightning + registry](../../adr/0002-hydra-lightning-registry.md) · [0003 nuScenes first](../../adr/0003-nuscenes-first-dataset.md) · [0004 Multi-teacher feature distillation](../../adr/0004-multi-teacher-feature-distillation.md)

## Context
This is a greenfield package; the only code so far is a scaffold. Forces from the spec:
- Everything is YAML-driven (S1).
- The model takes a dict of modalities and returns a dict of task outputs (S2).
- Training is identical on CUDA, MPS and CPU (S4).
- Tests run offline and on CPU in under 5 minutes (S10).
- The default resolution is 448×256, the MPS batch is 16 on the 32 GB M6, and CUDA will be checked on a cloud GPU later.
- Later specs add detection and planning heads and more modalities, so extension points matter more than PoC speed.

## Options considered
| Option | Summary | Pros | Cons | Risk | Effort |
|---|---|---|---|---|---|
| **A** | Hydra/OmegaConf configs, a component **registry** (`name:` keys), PyTorch Lightning trainer | Composable YAML and CLI overrides; Lightning handles CUDA/MPS/CPU, AMP, DDP, checkpointing and loggers; the registry means a config cannot import arbitrary code | Two frameworks to learn; Lightning abstractions get in the way of unusual loops | Low | M |
| B | Plain PyTorch loop, Pydantic-validated YAML | Minimal deps, full control, strong validation | Device, precision, DDP, checkpoint and logger code must be written and maintained, which duplicates Lightning; no config composition | Med (bugs in hand-written infrastructure) | L |
| C | Build on MMEngine/MMDetection, or fork the RADIO research code | Detection heads available later | Heavy, MPS support weak, config DSL is Python and not YAML, research-code licence and quality | High | M |

**Decision: A.** It meets S1, S4 and S10 with mainstream, maintained tools, and it is reversible: the model and task code are plain `nn.Module`s with no Lightning imports, so they can be moved to another trainer. See ADR-0002.

## Architecture
```mermaid
flowchart LR
  subgraph Data
    DS[Dataset adapters<br/>nuscenes · image_folder · synthetic · waymo stub] --> DM[OmniDataModule<br/>transforms 448×256]
    TC[(Teacher cache<br/>safetensors)] -. offline mode .-> DM
  end
  DM -->|Batch dict| LM
  subgraph LM[OmniLightningModule]
    direction LR
    subgraph OM[OmniModel  ← exported]
      ENC[ModalityEncoders<br/>image→ConvNeXt-T · dummy_lidar] --> FUS[Fusion sum@s16] --> NECK[FPN-lite neck<br/>dense s16 + summary]
      NECK --> H1[Task head distill_dinov3]
      NECK --> H2[Task head distill_siglip2]
      NECK -.-> HN[future: detection / planning]
    end
    TP[TeacherProvider<br/>online: DINOv3, SigLIP2 frozen<br/>offline: from batch] --> LOSS
    H1 --> LOSS[Task losses + weighting]
    H2 --> LOSS
  end
  LM --> LOG[Logger: MLflow / W&B / none<br/>ckpts, PCA images]
  CKPT[(checkpoint)] --> EVAL[cli.eval<br/>agreement · zero-shot · PCA]
  CKPT --> EXP[cli.export<br/>ONNX · CoreML]
```

## Interfaces
All public types live in `omni_vision.core.types`.

```python
Batch = dict[str, Any]
# "image": Tensor[B,3,H,W] float32 in [0,1]. Each network normalizes internally,
#          so export and inference take raw [0,1] RGB.
# "lidar"... optional modalities
# "meta":  list[dict] (sample_token, camera, scene_token, scene_description, ...)
# "teacher/<name>/summary|dense": present only in offline mode

@dataclass
class Features:
    dense: Tensor            # [B, C_n, H/16, W/16]   (C_n = neck.out_channels, default 512)
    summary: Tensor          # [B, C_s]               (C_s = 768, pooled stage 4)
    pyramid: list[Tensor]    # backbone stages, strides 4/8/16/32 (for future detection heads)

TeacherOutput = dict[str, Tensor]   # {"summary": [B,D], "dense": [B,D,h,w]}
TaskOutput = dict[str, Tensor]      # task-specific; distill: {"summary","dense"}
ModelOutput = dict[str, TaskOutput] # keyed by task name
```

**Registry** (`omni_vision.core.registry`). Configs select a component with a `name:` key; the remaining keys are passed as keyword arguments. Hydra's `_target_` is **not** used, so a config cannot import arbitrary code.
```python
register(group: Literal["modality","backbone","neck","fusion","head","task","teacher","dataset","loss"], name: str) -> Callable[[T], T]
build(group: str, cfg: Mapping[str, Any], **extra) -> Any   # raises UnknownComponentError(group, name, available)
```

**Model**
```python
class ModalityEncoder(nn.Module):           # registry "modality"
    modality: ClassVar[str]; stride: int = 16; out_channels: int
    def forward(self, x: Tensor) -> Tensor | list[Tensor]
class OmniModel(nn.Module):
    def __init__(self, encoders: nn.ModuleDict, neck: nn.Module, fusion: nn.Module, tasks: nn.ModuleDict) -> None
    def features(self, inputs: Mapping[str, Tensor]) -> Features
    def forward(self, inputs: Mapping[str, Tensor]) -> ModelOutput
```
- The `image` encoder wraps a timm backbone (`features_only=True`, `out_indices=(0,1,2,3)`) and returns the pyramid.
- Other encoders return stride-16 maps. The fusion step projects them with a 1×1 convolution and adds them to the neck's dense map.
- `forward` checks that `H % 32 == 0` and `W % 32 == 0` (AC2.5). It also checks that each task's `requires` modalities are present, raising `MissingModalityError(task, modality)` otherwise (AC2.2).

**Tasks** (`omni_vision.tasks`)
```python
class Task(nn.Module):                      # registry "task"
    name: str; requires: tuple[str, ...]; weight: float
    def forward(self, f: Features) -> TaskOutput
    def loss(self, out: TaskOutput, target: TeacherOutput) -> dict[str, Tensor]   # {"loss", "summary_cos", "summary_l1", "dense_cos"}
    def metrics(self, out: TaskOutput, target: TeacherOutput) -> dict[str, Tensor]
class DistillFeatureTask(Task):             # "distill_feature"
    # teacher: str. Summary adaptor: MLP C_s→hidden→D. Dense adaptor: 1×1-conv MLP C_n→hidden→D.
    # loss = w_sc·(1−cos) + w_sl·smoothL1 on summary + w_dc·(1−cos) per dense location.
    # The student's dense map is bilinearly resized to the teacher's (h,w) when the grids differ (AC3.4).
```
Total loss = Σ task.weight · task.loss["loss"]. Learned uncertainty weighting is available with `loss_weighting: uncertainty`.

**Teachers** (`omni_vision.teachers`). These are frozen: `requires_grad_(False)`, `.eval()` is enforced on every `train()` call, they run under `torch.no_grad()`, and they are **not** part of `OmniModel`.
```python
class Teacher(nn.Module):                   # registry "teacher"
    name: str; embed_dim: int; patch_size: int
    def forward(self, image01: Tensor) -> TeacherOutput
class TeacherProvider:                      # mode: online | offline
    def __call__(self, batch: Batch) -> dict[str, TeacherOutput]
```
- `dinov3`: HF `facebook/dinov3-vitb16-pretrain-lvd1689m`, normalized with ImageNet statistics. Its `last_hidden_state` is `[CLS, 4×register, patches]`, so summary = CLS and dense = the patches reshaped to `[B,768,16,28]`.
- `siglip2`: HF `google/siglip2-base-patch16-256`, normalized with mean/std 0.5, run with `interpolate_pos_encoding=True`. Summary = the pooled (MAP-head) embedding `[B,768]`; dense = the vision `last_hidden_state` reshaped to `[B,768,16,28]`. It also provides `encode_text(prompts) -> [P,768]` for zero-shot (AC2.4, AC7.2).
- Tests register tiny random teachers (`tiny_vit`) with the same interface, so they need no network.

**LightningModule**
```python
class OmniLightningModule(L.LightningModule):
    def __init__(self, cfg: dict) -> None    # builds the model, tasks and TeacherProvider from cfg; save_hyperparameters(cfg) as a plain dict
```
- `training_step` and `validation_step` log `train/loss`, `train/<task>/<component>`, `lr`, `throughput_img_s` and `mem_gb`.
- The optimizer is AdamW (lr 1e-3 for heads, 2e-4 for the backbone), with cosine decay after warmup.

**CLIs** (Hydra apps, `python -m omni_vision.cli.<x>`). Each also has a `make` target.
- `train`: `experiment=…` with overrides. It writes the resolved config to `outputs/<date>/<time>/.hydra` and to the tracker.
- `eval ckpt=… [eval.prompts=configs/eval/prompts_driving.yaml]` writes `eval.json` and `pca/*.png`.
- `export ckpt=… format=onnx|coreml` writes `export/<name>.{onnx,mlpackage}` and runs a parity check. Its input is `image [1,3,256,448]` in [0,1]; its outputs are `<task>.summary` and `<task>.dense`.
- `cache_teachers data=… out=…` writes the teacher cache.

## Config tree
```
configs/config.yaml           defaults: model=omni_convnext_tiny, teachers=[dinov3_vitb16,siglip2_base],
                              tasks=[distill_dinov3,distill_siglip2], data=nuscenes_mini, trainer=auto,
                              logger=mlflow, optim=adamw_cosine, seed=42
configs/{model,teachers,tasks,data,trainer,logger,optim,eval,experiment}/*.yaml
```
- Tasks are composed as `tasks@tasks.<name>` and teachers as `teachers@teachers.<name>`, so removing one is `~tasks.distill_siglip2` (AC1.4).
- `experiment/poc_distill.yaml` sets 448×256, `batch_size` (16 on MPS, 64 on CUDA, chosen through `trainer`-specific defaults), 20 epochs and EMA.

## Data model
- **nuScenes reader**: loads `scene.json`, `sample.json`, `sample_data.json` and `calibrated_sensor.json`/`sensor.json` from `<root>/<version>/`. It keeps the `sample_data` rows where `is_key_frame` is true and the channel is in `cameras`. The val split holds the last `val_scenes` scenes, in sorted order (2 by default for mini), so no scene is in both splits (AC5.1).
- **Transforms**: train uses a random resized crop to 448×256 (scale 0.6–1, ratio about 1.75) plus horizontal flip; val uses resize and center crop. Teachers and student see the **same** augmented tensor.
- **Teacher cache**: shards `cache/<run>/<teacher>/shard-XXXXX.safetensors` hold fp16 `summary` and `dense` keyed by `sample_token:camera`. A `manifest.json` records `{teachers:{name:hf_id+revision}, resolution, transform_hash, dataset, version}`. It is append-only, and rollback means deleting the folder.
- **Checkpoints** are Lightning `.ckpt` files whose hparams are plain containers, so eval and export load them with `torch.load(weights_only=True)`.

## Error handling and edge cases
| Case | Behaviour |
|---|---|
| Unknown registry name | `UnknownComponentError` names the group, the name and the sorted list of available names (AC1.2) |
| Modality a task requires is missing | `MissingModalityError(task, modality)` (AC2.2) |
| H/W not divisible by 32 | `ValueError("input H,W must be divisible by 32 …")` (AC2.5) |
| Requested accelerator unavailable | `AcceleratorUnavailableError` with a hint (for example `trainer=cpu`), raised before any model is built (AC4.2) |
| Gated HF model / no token | Catch `GatedRepoError`/401 and re-raise `TeacherAccessError` with the licence URL and `export HF_TOKEN=…` (AC10.3) |
| Dataset root missing or wrong | `DatasetNotFoundError` showing the expected tree and `scripts/download_nuscenes_mini.sh` (AC5.3) |
| Empty image folder | `ValueError` (AC5.4) |
| Waymo | `NotImplementedError` that points to `omni_vision.data.datasets.base.DatasetAdapter` (AC5.5) |
| Cache mismatch or augmentation with offline mode | `TeacherCacheMismatchError` listing the differing manifest keys (AC9.3) |
| CoreML on non-macOS | `RuntimeError` saying CoreML export needs macOS (AC8.2) |
| W&B without key | `WANDB_MODE=offline` is forced and a warning is logged (AC6.2) |

## Security
- **Secrets**: `HF_TOKEN` and `WANDB_API_KEY` come from the environment only. They are never logged; the config snapshot strips any key matching `*token*`/`*key*`. gitleaks runs in pre-commit and CI.
- **Code-execution surfaces**: no `_target_` in configs (registry only). Checkpoints load with `weights_only=True`. HF loads use `trust_remote_code=False`, and teacher revisions are pinned in config.
- **Supply chain**: deps are pinned through `uv.lock`, with Dependabot, pip-audit, dependency-review and an SBOM.
- **Data licensing**: nuScenes, Waymo and DINOv3 are non-commercial or gated, as documented in the README. Datasets and weights are never committed (gitignored; 500 KB large-file hook).
- **STRIDE**: the inputs are local files and config. Tampering with a checkpoint is mitigated by `weights_only`. There is no network service, so spoofing, repudiation and denial of service do not apply.

## Observability
- Every `log_every_n_steps` (default 20): losses per task and component, lr, img/s, and `torch.cuda.max_memory_allocated` or `torch.mps.current_allocated_memory`.
- Every validation epoch: per-teacher agreement metrics and a PCA image grid (4 samples).
- At run start: device, precision, git SHA, resolved config, package versions.

## Test approach
| Acceptance criteria | Level | Notes |
|---|---|---|
| AC1.1–AC1.4 | unit / integration | Hydra `compose` API on the repo configs; registry errors; override snapshot via `fast_dev_run` |
| AC2.1–AC2.3, AC2.5 | unit | Shape contracts with `pretrained=False` and tiny teachers; `dummy_lidar` encoder |
| AC2.4, AC7.1–AC7.3 | integration | Eval CLI on a synthetic checkpoint with a tiny SigLIP-like teacher that has a text tower |
| AC3.1–AC3.5 | unit + integration | Gradient and frozen-teacher assertions; 50-step CPU loss decrease |
| AC4.1–AC4.3 | unit | Device availability mocked through `torch.cuda.is_available` / `torch.backends.mps.is_available` |
| AC4.4 | manual / e2e | Real PoC run on the M6, with evidence in `status.md` |
| AC5.1–AC5.6 | integration | Fake nuScenes tree fixture (3 scenes, tiny JPEGs); script tested with `bash` in a subprocess |
| AC6.1–AC6.4 | integration | Local MLflow file store in `tmp_path`; resume from `last.ckpt` |
| AC8.1–AC8.3 | integration | ONNX plus onnxruntime parity; CoreML test `skipif not darwin` (runs locally, skipped in Linux CI) |
| AC9.1–AC9.3 | integration | Cache on the synthetic set, then compare offline and online loss |
| AC10.1–AC10.3 | CI + unit | `network` marker deselected by default; mocked `GatedRepoError` |

## Rollout and rollback
- This is a new package, so there is no migration. Each sub-issue ships as one squash-merged PR and can be reverted with `git revert` of that PR.
- Optional heavy deps go in extras (`export`, `wandb`), so the core install stays small.
- Model and data formats are versioned: the checkpoint hparams carry `omni_vision.__version__`, and the cache manifest carries `version`.

## Risks and open questions
- **MPS op coverage or fp16 numerics** (for example interpolate antialias or some norms). Mitigation: `PYTORCH_ENABLE_MPS_FALLBACK=1`, a `precision=32` override, and an MPS smoke test (marked `mps`, run locally).
- **The SigLIP2 fixed-resolution model at 448×256** relies on position-embedding interpolation, which may degrade the teacher's quality. Mitigation: a config switch to the NaFlex variant (`google/siglip2-base-patch16-naflex`) or to 256×256 for SigLIP only, with the student's dense map resized (AC3.4).
- **HF API drift** for the DINOv3 and SigLIP2 classes. Mitigation: pin the minimum `transformers` version and pin model revisions in config.
- **CUDA not verified on real hardware** until the cloud-GPU follow-up.

## Revision 2 (2026-12-30): remaining work T3–T10
**Status:** Proposed, awaiting approval. The approved design above still holds. This section records what T1 and T2 changed, and the decisions the remaining sub-issues need.

### What T1 and T2 changed
| Area | As built | Effect on T3–T10 |
|---|---|---|
| Built-in components | `omni_vision.components` imports every built-in and re-exports `build`, `available` and `build_teachers`. `core.registry` knows no components (CodeQL flagged both unused side-effect imports and cyclic imports). | Each new component (`dinov3`, `siglip2`, `nuscenes`, `image_folder`, `waymo`) is added to `components.BUILTINS`. Code that builds components imports from `omni_vision.components`, never from a module that `components` imports. |
| Teachers in checkpoints | Teachers are submodules of `OmniLightningModule`, but `on_save_checkpoint` drops `teachers.*` and `strict_loading=False`. | Eval (T7) and export (T8) rebuild the student from `hyper_parameters` and load the `model.*` keys only. Teachers come from config, never from a checkpoint. |
| Trainer and logger | `training/trainer.py` drops `batch_size`, `compile` and `env` from the trainer config and maps `precision: auto` to Lightning's default. `build_logger` accepts only `none`. | T3 replaces the device handling; T6 replaces the logger. |
| Observability | `training_step` already logs `lr`, `throughput_img_s` and `mem_gb` (CUDA peak, MPS current). | T6.3 adds the TC58 assertions and the non-finite-loss guard rather than a new callback. |
| Teacher provider | `TeacherProvider` has `online` and `offline` modes; offline reads `teacher/<name>/{summary,dense}` from the batch. | T9 adds the cache reader, the manifest check and the augmentation guard around it. |
| Test warnings | pytest turns warnings into errors, except Lightning's `PossibleUserWarning` and its deprecated-`LeafSpec` `FutureWarning`. | New third-party warnings get a narrow, commented filter; our own code must not warn. |

### Decisions for the remaining work
**D1. Logger factory in its own module (`training/loggers.py`).**
Options: (a) extend `training/trainer.py`; (b) move `build_logger` to `training/loggers.py`.
Choice: **b**. T3 (device layer) and T6 (tracking) would otherwise edit the same function, which blocks running them in parallel. Reversible: it is one import.

**D2. Device layer (`utils/device.py`).**
`resolve_device(trainer_cfg) -> DeviceChoice(accelerator, precision, env, batch_size)` runs **before** the model is built (AC4.2):
- `cpu` gives `32-true`; `mps` gives `32-true` (was `16-mixed`; see D17); `cuda` gives `bf16-mixed` (AC4.1).
- `auto` picks CUDA, then MPS, then CPU with `torch.cuda.is_available()` and `torch.backends.mps.is_available()`, and logs the choice (AC4.3).
- An explicit `mps` or `cuda` that is unavailable raises `AcceleratorUnavailableError`, naming the accelerator and suggesting `trainer=cpu`. It never falls back (AC4.2).
- `env` (for example `PYTORCH_ENABLE_MPS_FALLBACK=1` from `trainer/mps.yaml`, a spec constraint) is applied to `os.environ` before the trainer starts, and logged. **As built (T3):** torch reads `PYTORCH_ENABLE_MPS_FALLBACK` once, when it loads its MPS kernels, so setting it from config has no effect in the same process. `apply_env` therefore warns with the `export` command when it was not set at startup, and `make train` exports it. The PyTorch guidance treats the fallback as a development aid, so the MPS smoke test (TC27) also records which ops fell back. If none do, a later change can turn the default off.
- `compile: true` wraps the student with `torch.compile` before fit; it stays off by default (gains must be measured).

**D3. Hugging Face teachers.**
Options: (a) `transformers` `AutoModel` with a pinned `revision` and `trust_remote_code=False`; (b) timm or torch.hub ports of DINOv3 and SigLIP2.
Choice: **a**. It is the official distribution of both models, and the spec already lists `transformers`. DINOv3 needs `transformers>=4.56`. Unit tests build tiny random models from `DINOv3ViTConfig` and `SiglipConfig`, so no download happens. `GatedRepoError`, HTTP 401 and `LocalEntryNotFoundError` map to `TeacherAccessError` with the licence URL and `export HF_TOKEN=…` (AC10.3).

**D4. Export through `torch.export`.**
Options: (a) `torch.onnx.export` with the TorchScript tracer; (b) `torch.export.export(ExportWrapper)` then `torch.onnx.export(..., dynamo=True)` for ONNX and `coremltools.convert(exported_program)` for CoreML.
Choice: **b**. TorchScript has been deprecated since PyTorch 2.10, and both converters accept an `ExportedProgram`. `ExportWrapper(OmniModel)` takes `image [1,3,256,448]` in [0,1] and returns a flat tuple ordered as `<task>.summary, <task>.dense`, so the graph holds only the student, neck and heads (AC8.3).
**Risk:** ConvNeXt's channels-last LayerNorm and bilinear interpolation are the ops most likely to fail conversion. This is the least certain work left, so T8.1 starts with an export spike on `convnext_atto`.

**D5. Tracking.**
- MLflow is the default logger (`lightning.pytorch.loggers.MLFlowLogger`). The run records the resolved config (redacted), the git SHA and package versions.
- W&B is an optional extra. Without `WANDB_API_KEY` it forces `WANDB_MODE=offline` and logs a warning (AC6.2).
- `none` writes nothing (AC6.3).
- `ModelCheckpoint` saves `best` (on `val/loss`) and `last`, and `ckpt_path=` resumes (AC6.4).
- Redaction replaces the values of keys matching `*token*`, `*key*`, `*secret*` or `*password*` with `***` before any config reaches a tracker or file (TC56).

**D6. Images without matplotlib.**
PCA images (T6.3, T7.3) project features to 3 channels with `torch.pca_lowrank` and write PNGs with Pillow, which is already installed through torchvision. That avoids a plotting dependency.

**D7. Teacher cache format.**
`safetensors` shards (already installed through timm and transformers), fp16, keyed `<sample_token>:<camera>`. The manifest is JSON. Offline mode with `data.augment=true` is refused (AC9.3), because cached features match only the un-augmented view.

**D8. Non-finite loss guard.**
`training_step` raises `FloatingPointError` naming the task and component when the total loss is not finite. Lightning stops the run, and the last checkpoint stays valid (TC60).

**D9. One PR at a time from `main`.**
T2 used stacked PRs, which needed retargets and rebases after each squash merge. From T3 on, each PR branches from an up-to-date `main` and merges before the next one starts. A sub-issue over about 400 lines ships as 2–3 sequential PRs, all `Part of #n` except the last, which says `Closes #n`.

### New dependencies (approval needed, per AGENTS.md)
| Package | Where | Why | Licence | Notes |
|---|---|---|---|---|
| `transformers>=4.56` | core | DINOv3 and SigLIP2 teachers (T4); already a spec constraint | Apache-2.0 | Large, actively maintained by Hugging Face; pin revisions in config |
| `mlflow` | core | default tracker (T6, AC6.1) | Apache-2.0 | Heavy (SQLAlchemy, Alembic, Flask). `mlflow-skinny` lacks the SQLite store our default URI uses |
| `wandb` | extra `wandb` | optional tracker (AC6.2) | MIT | Not installed by default |
| `onnx`, `onnxscript`, `onnxruntime` | extra `export` | ONNX export and parity check (T8) | Apache-2.0 / MIT | `onnxscript` is required by the `dynamo=True` exporter |
| `coremltools` | extra `export` | CoreML export (T8, AC8.2) | BSD-3-Clause | Parity test runs only on macOS |

`make setup` installs the `export` extra, so CI runs the ONNX parity test with no workflow change. The CoreML test is skipped on Linux.

### Risks added
- **`transformers` API drift for DINOv3 and SigLIP2.** Mitigation: minimum version pin, pinned model revisions, tiny-config unit tests, and the `network` test TC55 run locally before T10.
- **MLflow's dependency tree** may bring new pip-audit or dependency-review findings. Mitigation: triage them in T6, and fall back to `mlflow-skinny` with a file store if the tree cannot be made clean.
- **Export parity on CoreML fp16** may exceed 1e-2 for dense outputs. Mitigation: compare in fp32 compute precision first, and record the measured error.

## Revision 3 (2026-12-30): corrections before T4–T10
**Status:** Approved (2026-12-30, @claudiu-decean), with option A for D15. Revision 2 still holds except where a decision below replaces it. The evidence is a review of the code at 5c480fc and spikes in a throwaway copy (macOS, Apple M6, torch 2.16.0, Python 3.12).

### What the spikes showed
| Question | Result |
|---|---|
| Do the new dependencies resolve together? | Yes: transformers 5.27.1, mlflow 3.19.0, wandb 0.32.0, onnx 1.24.0, onnxscript 0.7.2, onnxruntime 1.32.0, coremltools 9.0. `pip-audit` reports nothing beyond the ignored Pillow CVE (#13). |
| Does `torch.export` handle the student? | Yes, for `convnext_atto` and `convnext_tiny` at 448×256. |
| ONNX parity (AC8.1, limit 1e-3) | Largest error 3.3e-6. |
| CoreML fp32 parity | Largest error about 3e-6 (`convnext_atto`); below 1e-5 for `convnext_tiny`. |
| CoreML fp16 parity (AC8.2, limit 1e-2 absolute) | **Not reliable.** `convnext_tiny` with random weights reaches 0.0107 on `CPU_ONLY` and 0.0075 on `ALL`. The error is about 1% of the output's largest value, so scaling the outputs by 10 gives 0.073. |
| Do the HF model classes match the design? | DINOv3: yes (CLS, 4 registers, patches). SigLIP2: the checkpoint is `model_type: siglip`, and non-square input works with `interpolate_pos_encoding=True`. In transformers 5, `get_text_features` returns an output object, not a tensor. |

coremltools 9.0 warns that it was tested only up to torch 2.7. A script that converted several models in one process also exited once without a traceback, after converting `convnext_tiny`; one conversion per process worked in all 7 runs. The cause is not known.

### Decisions
**D10. Teacher dimensions do not require teacher models.**
Today `OmniLightningModule` builds every active teacher just to read `embed_dim`. Offline training (AC9.2), export and student loading would therefore download gated weights.
Options: (a) add `embed_dim` to the teacher configs; (b) take the dimensions from the source at hand.
Choice: **b**, because a hand-written value can disagree with the model. Online mode reads the built teachers, offline mode reads the cache manifest, and a checkpoint stores `teacher_dims` in `on_save_checkpoint`. `TeacherProvider` takes teacher names in offline mode, not modules.

**D11. One student loader (`training/checkpoint.py`).**
`load_student(ckpt_path, weights="auto"|"ema"|"raw") -> LoadedStudent(model, cfg, teacher_dims)` uses `weights_only=True`, sets `pretrained=false` so no backbone is downloaded, and never builds a teacher. `auto` prefers EMA weights when the checkpoint has them. Export (T8) and eval (T7) share it.

**D12. EMA over the student only.**
Options: (a) Lightning's `EMAWeightAveraging`; (b) a small callback over `module.model`.
Choice: **b**. Lightning's callback copies the whole LightningModule, including both frozen ViT-B teachers. Ours keeps a shadow of the student, swaps it in for validation (so `best` is chosen on EMA weights) and saves it in the checkpoint for D11.

**D13. Redaction covers every path to a tracker (extends D5).**
`save_hyperparameters(cfg)` makes Lightning send the raw config to the logger at fit start. Use `save_hyperparameters(cfg, logger=False)` and log the redacted config ourselves. Redaction also strips `user:password@` from URL values, because `MLFLOW_TRACKING_URI` can carry credentials and no key pattern matches it. The config stored in the checkpoint is redacted the same way.
Hydra's own `.hydra/` snapshot keeps `${oc.env:...}` references unresolved, but it does record literal command-line overrides. The README will say to pass secrets through the environment only.

**D14. SigLIP2 text tower is opt-in.**
The `siglip2` teacher takes `load_text: false` by default. Training needs only the vision tower, and unified memory on the 32 GB Mac is limited. Zero-shot eval sets it to `true`. `encode_text` lower-cases prompts, pads to 64 tokens and reads the text model's pooled output.

**D15. CoreML precision and tolerance (changes AC8.2; option A approved).**
| Option | Result |
|---|---|
| **A (chosen)** | Keep fp16 as the default, since it suits the Neural Engine. Its limit becomes **relative**: max abs error ≤ 2% of the output's max abs value. `precision=fp32` is also available and keeps the absolute 1e-2 limit. |
| B | Export fp32 by default and keep the absolute 1e-2 limit. Exact, but not suited to the Neural Engine. |
| C | Leave AC8.2 as is. The check would probably fail on trained weights. |

The converter runs in its own process per export, which the CLI already does.

**D17. Full precision on MPS (changes AC4.1; approved 2026-12-30).**
With torch 2.16.0 on macOS 27.2.1 (M6), training under autocast on MPS randomly corrupts Adam's state: `exp_avg_sq`, a sum of squares, turns negative, and weights then become NaN although every gradient is finite. Each row is 16 fresh processes of 12 steps with the tiny config:

| Setup | Runs without NaN |
|---|---|
| `16-mixed` | 4 |
| `16-mixed`, `torch.mps.synchronize()` after backward / before the step | 4 / 4 |
| `16-mixed`, autocast cache off | 7 |
| `16-mixed`, AdamW written with plain arithmetic | 7 |
| `16-mixed`, fused AdamW | 10 |
| `16-mixed`, SGD | 16 |
| `bf16-mixed` | 7 |
| `32-true` | 16 (and 16 with fused AdamW) |

Updating one tensor at a time (`foreach=False`) did not help either: 12 of 25 runs failed. On the real student with SigLIP2 at batch 16, `32-true` ran at 12.1 img/s with 6.4 GB, and `16-mixed` at 8.3 img/s with 5.1 GB. So `32-true` is the default, and choosing mixed precision on MPS logs a warning. Re-test after a torch upgrade.

**D18. Cache command as built.**
`cache_teachers` takes the training config and writes to `teacher_provider.cache_dir`, not to a separate `out=`. The same overrides then work for both commands. The manifest also stores `embed_dims` and an index of sample ids, and is written last, so an interrupted cache is never used. Train with `teacher_provider.mode=offline data.augment=false`.

**D16. Dependency details (replaces the Revision 2 pins).**
- `transformers>=5,<6`: the spike ran on 5.27, and its text API differs from 4.x.
- `coremltools` gets the marker `sys_platform == 'darwin'`, so Linux CI does not install it.
- The Makefile's `RUN` and `setup` both pass `--extra export`, so every target uses the same environment.

### Prerequisites only the owner can provide
| Needed | For | State on 2026-12-30 |
|---|---|---|
| DINOv3 access on Hugging Face, plus `HF_TOKEN` | TC55, TC26, #12 | No token on this Mac. The repo is gated with **manual** approval, so the wait is outside our control. |
| nuScenes-mini download (registration required) | TC26, #12 | Not found under `data/nuscenes`. |
| A Pillow release that fixes CVE-2026-137940 | #13 | Blocked: 13.0.0 is still the latest release. |

T4–T9 can merge without any of these, because their CI tests use tiny random models and fake data.

### Risks added
- **Cache size.** Two teachers at fp16 take about 1.4 MB per image: roughly 3 GB for nuScenes-mini, but about 280 GB for trainval. T9 prints an estimate before it writes.
- **coremltools lags torch.** If a torch bump breaks conversion, CoreML export fails while ONNX keeps working. TC46 catches it, but only when run on a Mac.
