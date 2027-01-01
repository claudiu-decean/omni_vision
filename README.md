# omni-vision

Configurable multi-modal, multi-task vision module (PyTorch Lightning + Hydra) with DINOv3/SigLIP2 distillation

[![CI](https://github.com/claudiu-decean/omni_vision/actions/workflows/ci.yml/badge.svg)](https://github.com/claudiu-decean/omni_vision/actions/workflows/ci.yml)
[![CodeQL](https://github.com/claudiu-decean/omni_vision/actions/workflows/codeql.yml/badge.svg)](https://github.com/claudiu-decean/omni_vision/actions/workflows/codeql.yml)

It trains a small ConvNeXt-Tiny student to reproduce the features of two large vision models:
DINOv3 (dense and semantic) and SigLIP2 (aligned with text). The student can then be exported to
ONNX or CoreML. Everything is set in YAML under [`configs/`](configs/).

## Quickstart
You need [uv](https://docs.astral.sh/uv/). This runs offline on random data and tiny random teachers:
```bash
make setup
make train ARGS="data=synthetic trainer=cpu trainer.max_epochs=1 logger=none \
  teachers@teachers.dinov3=tiny_vit teachers@teachers.siglip2=tiny_vit \
  model.encoders.image.pretrained=false"
```

## Run the PoC
1. **DINOv3 access.** Accept the licence on
   [its model page](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m). Access is
   approved manually, so it can take a while. Then run `export HF_TOKEN=<your token>`.
2. **nuScenes-mini** (4 GB). Run `scripts/download_nuscenes_mini.sh` and follow its steps. The data
   goes to `data/nuscenes`; set `NUSCENES_ROOT` to use another folder.
3. **Train**, then evaluate and export:
```bash
make train-poc
make eval ARGS="ckpt=<run dir>/checkpoints/best.ckpt"
make export ARGS="ckpt=<run dir>/checkpoints/best.ckpt format=onnx"   # or format=coreml on macOS
```
The run folder is `outputs/poc_distill/<date>/`. Runs are tracked in a local MLflow store; to browse
them: `uv run --extra cpu --extra export mlflow ui --backend-store-uri sqlite:///mlflow.db`.

Useful overrides, passed as `make train-poc ARGS="..."`:

| Goal | Override |
|---|---|
| Train without DINOv3 | `~teachers.dinov3 ~tasks.distill_dinov3` |
| Choose the hardware | `trainer=mps`, `trainer=cuda` or `trainer=cpu` (default: best available) |
| Resume a run | `ckpt_path=<run dir>/checkpoints/last.ckpt`, with the same `freeze` |
| Start from another run's backbone | `init.ckpt=<run dir>/checkpoints/best.ckpt` (other modules: `"init.modules=[encoders.image,neck]"`) |
| Keep modules fixed | `"freeze=[encoders.image]"` |
| Train in stages (`configs/pipeline/`) | `make train-pipeline ARGS="pipeline=tiny"`; reuse a backbone with `stages.backbone.ckpt=<path>`; continue a stopped pipeline with `resume=<run dir>` |
| Use W&B, or no tracker | `logger=wandb` (needs the `wandb` extra) or `logger=none` |

**Faster training:** run the teachers once and reuse their features. This trains without
augmentation.
```bash
make cache-teachers ARGS="experiment=poc_distill teacher_provider.cache_dir=cache/mini"
make train-poc ARGS="teacher_provider.mode=offline teacher_provider.cache_dir=cache/mini data.augment=false"
```

## Detect 3D objects
This distills ConvNeXt-Tiny from DINOv3 and SigLIP2, then trains BEVFormer v2 on top of it, on the
six cameras of nuScenes-mini:
```bash
make train-pipeline ARGS="pipeline=bevformer_v2"
make eval ARGS="ckpt=<run dir>/detector/checkpoints/best.ckpt"   # scores, results file and BEV images
```

| Goal | Add to the pipeline's `ARGS` |
|---|---|
| Keep the backbone fixed (faster) instead of fine-tuning it | `stages.detector.freeze=[encoders.image]` |
| Use a backbone you already have | `stages.backbone.ckpt=<path>`; it must have used the same scene split. For one from `make train-poc`, also `\"common=['data.val_split=last']\"` |
| Continue a stopped pipeline | `resume=<run dir>` |

The stages are in [`configs/pipeline/bevformer_v2.yaml`](configs/pipeline/bevformer_v2.yaml), and the
detector is in `configs/experiment/bevformer_v2.yaml`. You can swap any part, for example
`model/bev_encoder=ipm` for a simpler BEV encoder; see
[how to add your own](docs/add-a-component.md). nuScenes-mini is too small for good scores: it shows
that everything works, and real quality needs the full dataset.

### Export the detector
```bash
make export ARGS="ckpt=<run dir>/detector/checkpoints/best.ckpt format=onnx"   # or format=coreml on macOS
```
The file takes one sample, without a batch axis, and the export checks it against PyTorch.

| Input | Shape | Content |
|---|---|---|
| `image` | `[T,N,3,H,W]` | RGB in [0, 1]; the current frame is last |
| `ego2img` | `[T,N,4,4]` | each frame's own ego frame (at its lidar time) to pixels of `image` |
| `ego_motion` | `[T-1,4,4]` | current ego frame to each earlier ego frame |
| `history_valid` | `[T-1]` | is there such a frame? bool in ONNX, int32 (0 or 1) in CoreML |

The two last inputs exist only with history (`data.history`). The outputs are
`detect_3d.scores` `[queries, classes]`, one score for each class of `DETECTION_CLASSES` in
`core/boxes.py`, and `detect_3d.boxes` `[queries, 9]`: `x, y, z, width, length, height, yaw, vx, vy`
in the current ego frame. There is no top-k or suppression, so pick the boxes by score.

- **Cameras:** as many and in the same order as `data.cameras` in training. Their calibration is an
  input, so another car needs no new export.
- **Images:** preprocess them as in training: resize so they cover `H`×`W` at their own aspect ratio,
  then crop the center.
- **After a resize, change `ego2img` too:** multiply `eval_image_matrix((height, width), (H, W))`
  from `data/transforms.py` by the matrix for the full-size image.
- **CoreML** detectors are fp32 only; fp16 is refused.

For an NVIDIA GPU, see the [cloud GPU runbook](docs/runbooks/cloud-gpu.md).

**Secrets:** pass `HF_TOKEN`, `WANDB_API_KEY` and tracker passwords through environment variables,
never as overrides. Hydra saves command-line overrides in the run folder as they are.

## Development
| Task | Command |
|---|---|
| Lint | `make lint` |
| Format | `make format` |
| Typecheck | `make typecheck` |
| Test | `make test` |
| Security audit | `make audit` |

Install git hooks once: `pre-commit install`.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow and [AGENTS.md](AGENTS.md)
for AI-agent instructions.

## Project docs
- Specs: [docs/specs/](docs/specs/)
- Architecture decisions: [docs/adr/](docs/adr/)
- How to [add or swap a component](docs/add-a-component.md)
- Runbooks: [docs/runbooks/](docs/runbooks/)

## License
The code is Apache-2.0; see [LICENSE](LICENSE). The data and models have their own terms, which also
affect what you may do with a trained student. This table is a summary, not legal advice:

| Item | Terms | Access |
|---|---|---|
| nuScenes | [Terms of use](https://www.nuscenes.org/terms-of-use): read them before any commercial use | Free account |
| Waymo Open Dataset (not implemented yet) | [Terms](https://waymo.com/open/terms/): read them before any commercial use | Free account |
| DINOv3 | [DINOv3 licence](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) | Manual approval on Hugging Face |
| SigLIP2 | [Apache-2.0](https://huggingface.co/google/siglip2-base-patch16-256) | Open |
