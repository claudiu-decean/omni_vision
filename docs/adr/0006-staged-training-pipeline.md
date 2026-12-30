# ADR-0006: Staged training as a chain of ordinary training runs

- **Status:** Accepted
- **Date:** 2026-12-30
- **Deciders:** @claudiu-decean, Claude

## Context
The backbone and the detector use different data shapes, tasks, optimizers and stopping rules. The second run needs weights from the first, and the backbone may be frozen.

## Decision
- We will add `cli.pipeline`, configured by `configs/pipeline/*.yaml`. Each stage is a normal `cli.train` run with its own overrides, run folder and checkpoints, started as a subprocess without a shell.
- We will add two general options to `cli.train`: `init` (load chosen modules from a checkpoint) and `freeze` (module paths that must not train). The pipeline only fills them in.
- A `pipeline.json` file records each stage's state, so a pipeline can resume.

## Consequences
- Positive: any stage can be run or debugged alone with the logged command. Teacher memory is released between stages. Multi-GPU training, which restarts the command once per GPU, works per stage. More stages need no code.
- Negative / trade-offs: one process start per stage, and the state file must be kept consistent.
- Follow-ups: gradual unfreezing inside a stage, if experiments need it.

## Alternatives considered
- One run that switches phase with a callback: rejected because the data, tasks and optimizer all change, and resuming becomes fragile.
- Stages inside one process: rejected because of memory left over from the first stage and multi-GPU restarts re-running earlier stages.
- A workflow tool (Airflow, DVC, Snakemake): rejected as too heavy for a short chain of local runs.
