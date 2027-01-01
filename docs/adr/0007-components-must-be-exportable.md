# ADR-0007: Components must be exportable

- **Status:** Accepted
- **Date:** 2027-01-01
- **Deciders:** @claudiu-decean, Claude

## Context
Spec 36 left detector export out. As a result, the detectors got code that ONNX or CoreML cannot take, and nobody noticed until the model was to be measured outside PyTorch. All of it could be written in another way with the same results.

## Decision
- We will require every registered neck, BEV encoder, temporal fusion and detection head to export through `torch.export` to ONNX and CoreML. The contract tests check it, also for the model of every experiment config.
- We will use the same code for training and export. The one difference is that a CoreML detector attends to all BEV cells, because CoreML needs fixed sizes.
- We will not fix a size that depends on the camera rig at export.
- We will check every exported file against PyTorch on two camera rigs, and CoreML files both on the CPU alone and with all compute units.
- CoreML detectors use fp32.

## Consequences
- Positive: any checkpoint can be exported, and a part that cannot be is found by its first test.
- Negative / trade-offs: authors must avoid Python numbers taken from tensors (`int()`, `.tolist()`), more than 5 dimensions, and operations that a converter lacks. Runtimes that need fixed sizes cannot run the ONNX file of `bevformer_v2`. CoreML is tested on a Mac only, because CI runs on Linux.
- Follow-ups: streaming export with the previous BEV map as an input; half precision if a target needs it.

## Alternatives considered
- Patches applied only during export: rejected because the exported model could differ from the trained one.
- A fixed number of cells per camera: rejected because it drops cells without an error on another rig.
- All cells in every format: rejected because it is slower, above all in training and for the large model.
- ONNX only: rejected by the owner.
