# Train on a cloud GPU

**Use this to** run the PoC on a rented Linux machine with an NVIDIA GPU.

> **Status:** not yet run on real NVIDIA hardware. The checks and config are tested; the training
> itself is not. Watch the first run closely and correct this page.

## Before you start
| Need | Details |
|---|---|
| GPU | 24 GB of memory for the default batch size of 64 (an estimate) |
| NVIDIA driver | **580 or newer**, NVIDIA's [minimum for CUDA 13.x](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html). The CUDA 13.2 toolkit itself ships with 595.45.04. |
| Tools | `git`, `make`, `curl` and [uv](https://docs.astral.sh/uv/) |
| Disk | About 40 GB: dataset, torch, models and checkpoints (an estimate) |
| Access | A Hugging Face token with DINOv3 access, and a nuScenes account |

You do not need to install the CUDA toolkit: the torch wheels include what they need.

## Steps
1. Check the driver version:
   ```bash
   nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
   ```
2. Get the code and the data. The script prints how to get the link:
   ```bash
   git clone https://github.com/claudiu-decean/omni_vision.git && cd omni_vision
   NUSCENES_MINI_URL='<link>' scripts/download_nuscenes_mini.sh
   ```
3. Enter the token without leaving it in the shell history:
   ```bash
   read -rs HF_TOKEN && export HF_TOKEN
   ```
4. Try one epoch, then do the full run. Use `tmux`, so a dropped connection does not stop it:
   ```bash
   scripts/cloud_gpu_run.sh trainer.max_epochs=1
   scripts/cloud_gpu_run.sh
   ```
5. Copy the results to your own machine **before** you delete the cloud machine:
   ```bash
   rsync -av <host>:omni_vision/{outputs,mlruns,mlflow.db} .
   ```
6. Delete the cloud machine, so it stops costing money.

## Train the 3D detector
Steps 1 to 3 are the same. On nuScenes-mini, run the whole pipeline:
```bash
make setup TORCH=cu132
make train-pipeline TORCH=cu132 ARGS="pipeline=bevformer_v2"
```
For the full dataset, unpack nuScenes `v1.0-trainval` into `NUSCENES_ROOT` (several hundred GB with the
sweeps, which are not used) and use the large model:
```bash
make train-pipeline TORCH=cu132 ARGS="pipeline=bevformer_v2 \
  \"common=['data.val_split=official','data.version=v1.0-trainval']\" \
  \"stages.detector.overrides=['experiment=bevformer_v2_base']\""
```
- **Try it first:** add `'trainer.max_epochs=1'` and `'+trainer.limit_train_batches=200'` to `common`, which applies to both stages, and check the memory with `nvidia-smi`. If it does not fit, add `'model.bev_encoder.bev_size=[100,100]'` or `'data.history=[]'` to the detector's list. Memory and speed of the large model have not been measured.
- **Samples per step:** the learning rate is for 8. That is `data.batch_size` (1) times `trainer.accumulate_grad_batches` (8) times the number of GPUs, so with 8 GPUs add `'trainer.accumulate_grad_batches=1'` to the detector's list.
- **Cropping:** images are 1600x900, and the large model cuts 130 pixels off the top and the bottom.

## If something goes wrong
| Symptom | Likely cause | Fix |
|---|---|---|
| `torch cannot see the GPU`, or `trainer requests CUDA, but it is not available` | Driver older than 580 | Use a newer machine image or update the driver |
| `CUDA out of memory` | Batch too large | Add `trainer.batch_size=32` |
| `cannot load teacher 'facebook/dinov3...'` | No access or no token | Request access, set `HF_TOKEN`, or add `~teachers.dinov3 ~tasks.distill_dinov3` |
| `training loss is not finite` | Numerical overflow | Resume from `last.ckpt` with `trainer.precision=32-true` or a lower `optim.lr` |
| The run was interrupted | Connection or spot instance lost | Add `ckpt_path=<run dir>/checkpoints/last.ckpt` |

When you run any other make target on this machine, add `TORCH=cu132`, for example `make eval TORCH=cu132 ARGS="..."`. Without it, make installs the CPU build of torch.
