# ADR-0002: Hydra configs, a component registry, and PyTorch Lightning

- **Status:** Accepted
- **Date:** 2026-12-30
- **Deciders:** @claudiu-decean, Claude

## Context
omni-vision must be built entirely from YAML (spec S1), train the same way on CUDA, MPS and CPU (S4), and accept new modalities and tasks without changing the training loop (S2).

## Decision
- We will compose configs with Hydra 1.3 and OmegaConf. Config groups are model, teachers, tasks, data, trainer, logger, optim and experiment.
- We will build components through an in-repo registry keyed by `name:`, not through Hydra `_target_`.
- We will train with PyTorch Lightning 2.x. Model and task code stays plain `nn.Module` with no Lightning imports.

## Consequences
- Positive: CLI overrides and composition come for free. Lightning provides accelerator and precision handling, DDP, checkpointing, and MLflow/W&B loggers. Configs cannot import arbitrary code. Model code is portable.
- Negative / trade-offs: there are two frameworks to learn, the registry is one more indirection, and Hydra changes the working directory and output layout (we set `hydra.job.chdir=false`).
- Follow-ups: revisit if a custom loop is needed, for example for RL planning.

## Alternatives considered
- A plain PyTorch loop with Pydantic YAML: rejected because it means re-implementing device, AMP, DDP and checkpoint handling.
- MMEngine/MMDetection: rejected because of weak MPS support, a Python-based config DSL, and its weight.
- Hydra `_target_` instantiation: rejected because a config could execute arbitrary import paths.
