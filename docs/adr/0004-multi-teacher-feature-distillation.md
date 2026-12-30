# ADR-0004: Multi-teacher feature distillation with per-teacher adaptors (AM-RADIO style)

- **Status:** Accepted
- **Date:** 2026-12-30
- **Deciders:** @claudiu-decean, Claude

## Context
We want one ConvNeXt-Tiny student that keeps DINOv3's dense and semantic features and SigLIP2's language-aligned embedding. The teachers have different feature spaces (768-d each, different normalization).

## Decision
- We will attach one MLP adaptor per teacher to a shared neck. Each adaptor produces a summary and a dense output.
- We will train with cosine plus smooth-L1 loss on the summary and cosine loss on the dense features. The student is resized to the teacher's grid, and the per-teacher loss weights are configurable.
- Both teachers see the same augmented 448×256 input.
- Teachers run online by default, with an optional offline fp16 cache.

## Consequences
- Positive: a proven recipe (AM-RADIO, Theia). Each adaptor is a task, so a teacher can be added or removed through config. The SigLIP adaptor output can be used directly with SigLIP2's text tower for zero-shot.
- Negative / trade-offs: no logit or contrastive term, so zero-shot quality depends on how closely the summary matches. Online teachers cost about 2× the student's compute per step.
- Follow-ups: try feature standardization (PHI-S) and a contrastive term with SigLIP text if zero-shot agreement is low.

## Alternatives considered
- Contrastive or logit KD only (CLIP-KD): rejected because it loses DINOv3's dense supervision.
- Sequential distillation (one teacher at a time): rejected because it takes longer and risks forgetting the first teacher.
