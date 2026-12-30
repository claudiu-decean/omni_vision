# Spec 0001: omni-vision PoC: configurable multi-modal multi-task module, ConvNeXt-T distilled from DINOv3 + SigLIP2

- **Status:** Approved (2026-12-30, @claudiu-decean)
- **Author:** Claude (agent) · **Approver:** @claudiu-decean · **Date:** 2026-12-30
- **Issue:** https://github.com/claudiu-decean/omni_vision/issues/2
- **PR:** (one PR per sub-issue)

## Problem
We need one perception backbone for automotive work: detection now, planning later. Large foundation models give strong representations but are too heavy for vehicle-class or Apple-silicon inference. DINOv3 gives dense and semantic features; SigLIP2 gives an image embedding aligned with language. Today there is no in-house module that does four things together: (a) takes several input modalities, (b) trains several task heads on one shared network, (c) is driven only by YAML config, and (d) trains the same way on NVIDIA GPUs and Apple-silicon laptops. Without it, each experiment means writing new training code, and results are not reproducible across machines.

## Goals
- A reusable Python package, `omni_vision`. It takes a dict of modality inputs and returns a dict of per-task outputs. Its models, tasks, data, trainer and logger are all chosen in YAML.
- A PoC in which a ConvNeXt-Tiny student is distilled from frozen DINOv3 ViT-B/16 and SigLIP2-B/16 teachers on nuScenes camera images. Training is started with one command on Apple MPS and on NVIDIA CUDA.
- A complete chain: data → train → track → evaluate → export. Every step can be reproduced from a saved config.

## Non-goals
- Detection, segmentation, tracking or planning heads. They come in later specs; the API only has to allow adding them.
- Working lidar, radar, CAN or text *input* encoders. Only the interface and a test double are in scope.
- A working Waymo loader. A config stub and the adapter interface are enough.
- Multi-node training, hyperparameter sweeps, or matching published RADIO numbers.
- Any commercial use of nuScenes, Waymo or DINOv3 weights, because their licences are non-commercial or gated.
- A hosted inference service.

## Users and stories

### S1: Config-driven composition
As an ML engineer, I want to build models, tasks, data, trainer and logger entirely from YAML, so that experiments can be changed and reproduced without code changes.

**Acceptance criteria**
- AC1.1: Given the repo configs, when I compose `experiment=poc_distill`, then the resolved config contains a student, a neck, two distillation tasks (`distill_dinov3`, `distill_siglip2`), a datamodule, a trainer and a logger. No values are missing (`???`).
- AC1.2: Given a config that names a component not in the registry (for example `model.encoders.image.name=foo`), when the model is built, then the build fails with an error that names the config path (e.g. `model.encoders.image.name`) and the unknown value, and lists the registered alternatives.
- AC1.3: Given a CLI override (for example `tasks.distill_siglip2.weight=0.5 data.batch_size=8`), when training starts, then the effective values are the overridden ones and are saved in the run's config snapshot.
- AC1.4: Given a task config that is removed from the `tasks` list, when the model is built, then that head and its loss are absent and training still runs.

### S2: Multi-modal in, multi-task / multi-modal out
As an ML engineer, I want one model interface that accepts a dict of modalities and returns a dict of per-task outputs, so that new modalities and tasks can be added without changing the training loop.

**Acceptance criteria**
- AC2.1: Given a batch `{"image": Tensor[B,3,H,W]}`, when the model runs forward, then it returns `{task_name: {...}}` with one entry per configured task. Each distillation task returns `summary [B,D_teacher]` and `dense [B,D_teacher,H/16,W/16]`.
- AC2.2: Given a task that requires a modality missing from the batch, when the model runs forward, then it raises an error that names both the task and the missing modality.
- AC2.3: Given a registered test-double modality encoder (for example `dummy_lidar`), when it is added in config, then its features are fused and the forward pass succeeds with no changes to the training loop or the tasks.
- AC2.4: Given the trained student and the SigLIP2 text tower, when I call zero-shot inference with a list of text prompts, then the output includes a text label and a score for each image. This is the text output modality.
- AC2.5: Given `H` or `W` not divisible by 32, when the model is built or run forward, then it fails with an error stating the stride requirement.

### S3: Multi-teacher distillation training
As an ML engineer, I want to distill DINOv3 and SigLIP2 into ConvNeXt-Tiny, so that I get a small backbone that keeps both teachers' representations.

**Acceptance criteria**
- AC3.1: Given frozen teachers, when a training step runs, then the teacher parameters get no gradients and stay unchanged, and the student and adaptor parameters are updated.
- AC3.2: Given each task's loss weight, when a step runs, then the logged total loss equals the weighted sum of the per-task losses. Each task's summary and dense loss components are logged separately.
- AC3.3: Given the synthetic dataset and tiny random teachers, when training runs for 50 steps on CPU, then the total loss at the end is lower than at the start.
- AC3.4: Given teacher and student feature grids of different sizes, when the dense loss is computed, then the student map is resized to the teacher's grid and the loss is finite.
- AC3.5: Given `pretrained=false` for the student, when the model is built, then no weights are downloaded and parameters are randomly initialised.

### S4: Cross-hardware training (NVIDIA, Apple silicon, CPU)
As an ML engineer, I want the same command to train on CUDA, MPS or CPU by choosing a trainer config, so that I can prototype on a Mac and scale on NVIDIA.

**Acceptance criteria**
- AC4.1: Given `trainer=cpu|mps|cuda`, when training starts, then Lightning uses that accelerator with the configured precision: `32-true`, `32-true` and `bf16-mixed` respectively.
- AC4.2: Given `trainer=mps` on a machine without MPS, or `trainer=cuda` without CUDA, when training starts, then it fails fast with a clear message naming the missing accelerator. It does not silently fall back.
- AC4.3: Given `trainer=auto`, when training starts, then it picks CUDA, then MPS, then CPU, in that order, and logs the choice.
- AC4.4: Given an Apple-silicon Mac, when `make train-poc` runs on nuScenes-mini, then it completes at least one epoch with no unsupported-operation errors.

### S5: Automotive data
As an ML engineer, I want to train on nuScenes camera images, and also on any image folder, so that the backbone is learned on driving scenes and can later be reused for detection and planning on the same data.

**Acceptance criteria**
- AC5.1: Given a nuScenes root with `v1.0-mini`, when the datamodule is set up, then it yields only camera keyframes. The cameras are configurable and default to all six `CAM_*`. The train and val splits are by scene, so no scene appears in both.
- AC5.2: Given each sample, then `meta` contains the sample token, camera name, scene token and scene description.
- AC5.3: Given a missing or wrong dataset root, when setup runs, then it fails with a message giving the expected layout and the download script to run.
- AC5.4: Given `data=image_folder` with a directory of JPEG or PNG files, when setup runs, then it yields those images. An empty directory raises an error.
- AC5.5: Given `data=waymo`, when setup runs, then it raises `NotImplementedError` and points to the adapter interface.
- AC5.6: Given `scripts/download_nuscenes_mini.sh`, when it is run without credentials, then it prints the registration and manual-download instructions and exits non-zero. It never embeds credentials.

### S6: Experiment tracking
As an ML engineer, I want every run tracked, so that I can compare experiments and reproduce any checkpoint.

**Acceptance criteria**
- AC6.1: Given `logger=mlflow` (the default), when a run finishes, then the MLflow store holds the run with the resolved config, the git commit SHA, per-step losses, checkpoints and at least one feature-PCA image.
- AC6.2: Given `logger=wandb` without `WANDB_API_KEY`, when training starts, then it runs offline or fails with a clear message. It never prompts interactively.
- AC6.3: Given `logger=none`, then training runs and nothing is written to a tracker.
- AC6.4: Given a training run, then the best and last checkpoints are saved, and they resume training with `ckpt_path=`.

### S7: Evaluation
As an ML engineer, I want label-free evaluation of the distilled student, so that I can judge how well it has been distilled before running downstream probes.

**Acceptance criteria**
- AC7.1: Given a checkpoint and a val split, when `omni_vision.cli.eval` runs, then it reports, for each teacher, the mean summary cosine similarity and the mean dense cosine similarity. The results are written to a JSON file and the tracker.
- AC7.2: Given a prompt set in YAML (for example night/day, rain/clear, intersection/highway), when eval runs, then it reports zero-shot top-1 agreement between the student, via its SigLIP adaptor, and the SigLIP2 teacher.
- AC7.3: When eval runs, then it writes PCA images of student vs. teacher dense features for N configurable samples.

### S8: Export
As a deployment engineer, I want to export the student for NVIDIA and Apple runtimes, so that it can be benchmarked on target hardware.

**Acceptance criteria**
- AC8.1: Given a checkpoint, when `omni_vision.cli.export format=onnx` runs, then an ONNX file (opset ≥ 17) is written. Its outputs match PyTorch within an absolute tolerance of 1e-3 when run under onnxruntime on the same input.
- AC8.2: Given macOS and `format=coreml`, when export runs, then an `.mlpackage` is written whose outputs match PyTorch: for fp16 (the default), the largest absolute error is at most 2% of that output's largest absolute value; for `precision=fp32`, within an absolute tolerance of 1e-2. On other platforms the command fails with a clear message.
- AC8.3: The exported graph contains only the student, neck and heads. The teachers are excluded.

### S9: Offline teacher-feature cache
As an ML engineer with limited compute, I want to precompute teacher features once, so that student training doesn't run the teachers every step.

**Acceptance criteria**
- AC9.1: Given `cli/cache_teachers.py` and a dataset, when it runs, then it writes fp16 safetensors shards keyed by sample id, plus a manifest that records the teacher ids, resolution and transform hash.
- AC9.2: Given `teacher_provider.mode=offline` and a matching cache, when training runs, then no teacher model is loaded, and the losses match online mode within 1e-2 on the same batch.
- AC9.3: Given a cache whose manifest does not match the current config, or random augmentation turned on, when training starts, then it fails with a message describing the mismatch.

### S10: Engineering quality
As a contributor, I want a fast, offline, CPU-only test suite and CI, so that changes are safe to merge.

**Acceptance criteria**
- AC10.1: `make lint typecheck test build` passes locally and in CI. Tests need no network and no GPU: real teachers are replaced by tiny random models, and network tests are marked and skipped by default.
- AC10.2: Every pull request runs CI, CodeQL, Semgrep, dependency review, gitleaks and the PR-title check, and cannot merge while they fail.
- AC10.3: Gated model access without `HF_TOKEN` fails with an actionable message, which is tested with a mock.

## Non-functional requirements
| Area | Requirement |
|---|---|
| Performance (CI) | Full test suite runs in < 5 min on a GitHub `ubuntu-latest` runner |
| Performance (train) | PoC throughput is measured and recorded for both M-series MPS and CUDA. There is no hard target for the PoC (see Q2). |
| Input | PoC default resolution is **448×256 (W×H)**, so the teacher patch grid is 28×16 and the student's stride-16 grid is 28×16. |
| Memory | The MPS default (batch 16, 448×256, online teachers) fits on the 32 GB M6. The CUDA default (batch 64) fits on a 24 GB GPU. An offline-cache config allows larger MPS batches. |
| Reproducibility | A fixed seed and the same device give identical first-step losses (CPU, deterministic). The run snapshot is enough to re-run. |
| Security | No secrets in the repo or logs. `HF_TOKEN` and `WANDB_API_KEY` come from the environment only. Checkpoints are loaded with `weights_only=True` where possible. |
| Observability | Losses, learning rate, throughput (img/s) and GPU/MPS memory are logged every N steps. |
| Licensing | The README documents the licence and gating of nuScenes, Waymo, DINOv3 and SigLIP2. |

## Constraints and dependencies
- Python 3.12, uv, PyTorch ≥ 2.6 (MPS support), Lightning 2.x, Hydra 1.3, timm, transformers (DINOv3 and SigLIP2 support), MLflow; onnx, onnxruntime and coremltools as the `export` extra.
- DINOv3 weights are gated on Hugging Face, so the licence must be accepted and `HF_TOKEN` set.
- nuScenes requires registration; mini is about 4 GB.
- MPS has no DDP and only partial op coverage, so `PYTORCH_ENABLE_MPS_FALLBACK=1` is set by the MPS trainer config.

## Open questions
| # | Question | Owner | Due |
|---|---|---|---|
| Q1 | ~~Teacher sizes~~: resolved, ViT-B for both. Larger teachers are a config option later. | @claudiu-decean | resolved |
| Q2 | ~~M6 memory~~: resolved, 32 GB, so the MPS default batch is 16. The throughput target is set after the first measured run. | @claudiu-decean | after PoC run |
| Q3 | ~~Resolution~~: resolved, 448×256 wide. | @claudiu-decean | resolved |
| Q4 | ~~CUDA access~~: resolved, cloud GPU later. CUDA is covered by mocked tests now, plus a `scripts/cloud_gpu_run.sh` runbook. The real CUDA run (AC4.1 for CUDA) is a follow-up. | @claudiu-decean | follow-up |

## Success metrics
- The PoC trains end to end on the M6 with nuScenes-mini, and the same command runs on CUDA.
- After the PoC run, the student reaches mean summary cosine ≥ 0.7 to both teachers on the val split (an initial bar, revisited after the first run).
- Adding a new task head needs only one new class and one YAML file, with no changes to the trainer.
