# ADR-0007: Components must export to ONNX

- **Status:** Proposed
- **Date:** 2027-01-01
- **Deciders:** @claudiu-decean, Claude

## Context
Spec 36 left detector export out. As a result, `bevformer_v2` got code that cannot be traced, and nobody noticed until the model was to be measured outside PyTorch. Only two operations were in the way.

## Decision
- We will require every registered neck, BEV encoder, temporal fusion and detection head to export to ONNX through `torch.export`. The contract tests check it, also for the model of every experiment config.
- We will use the same code for training and export. There is no patch and no separate export path.
- We will let sizes depend on the data instead of fixing them at export, so one file is right for every camera rig.
- CoreML stays limited to distilled students.

## Consequences
- Positive: any checkpoint can be exported, and a part that cannot be is found by its first test.
- Negative / trade-offs: authors must avoid Python numbers taken from tensors (`int()`, `.tolist()`) and operations without an ONNX translation. Runtimes that need static shapes cannot run `bevformer_v2`. The tests take longer.
- Follow-ups: streaming export with the previous BEV map as an input; static shapes if a target needs them.

## Alternatives considered
- Patches applied only during export: rejected because the exported model could differ from the trained one.
- A fixed number of cells per camera: rejected because it drops cells without an error on another rig.
- Attending to all cells: rejected as the default because it is slower, above all for the large model.
