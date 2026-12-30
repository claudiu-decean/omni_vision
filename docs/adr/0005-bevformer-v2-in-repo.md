# ADR-0005: BEVFormer v2 in plain PyTorch, as tasks on the shared OmniModel

- **Status:** Accepted
- **Date:** 2026-12-30
- **Deciders:** @claudiu-decean, Claude

## Context
We want camera 3D detection on the distilled ConvNeXt-Tiny, on CUDA and Apple MPS, with parts that can be swapped in YAML. The reference BEVFormer v2 code depends on MMDetection3D and custom CUDA kernels, which ADR-0002 already rejected.

## Decision
- We will implement BEVFormer v2 in this repo with standard PyTorch operations. Deformable attention uses `grid_sample`.
- We will extend `OmniModel` with an optional BEV encoder instead of adding a second model class. `Features` gains `levels`, `views` and `bev`.
- The BEV detector and the perspective detector are both ordinary tasks, so the v2 loss is the existing weighted task sum.
- Each exchangeable part gets a registry group, a documented contract, a check at build time and a shared contract test suite. A second BEV encoder (`ipm`) proves that the contract holds.
- We will compute the nuScenes metrics in this repo and check them against the official devkit, which runs only in an isolated environment.

## Consequences
- Positive: runs on MPS and CPU; one training loop, checkpoint format and loader; perspective supervision is switched on or off by adding or removing a task.
- Negative / trade-offs: we own the geometry, attention and metric code; released BEVFormer checkpoints cannot be loaded; `grid_sample` is likely slower on CUDA than custom kernels.
- Follow-ups: Group DETR, future frames, geometric augmentation, detector export.

## Alternatives considered
- MMDetection3D plus the reference code: rejected because of custom CUDA kernels, no MPS support and Python-based configs.
- A separate detector model and Lightning module: rejected because it duplicates training, checkpoint, EMA and eval code.
- BEVFormer v1: rejected by the owner. v2 was designed to adapt modern image backbones.
- `nuscenes-devkit` as a dependency: not possible, because it requires `numpy<2`.
