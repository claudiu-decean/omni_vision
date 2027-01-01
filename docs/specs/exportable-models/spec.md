# Spec (draft): Every model exports to ONNX by default

- **Status:** Draft, needs approval
- **Author:** Claude (agent) · **Approver:** @claudiu-decean · **Date:** 2027-01-01
- **Issue:** (after approval; the folder then gets its number)

## Problem
`cli.export` handles only the distilled student. It refuses every detector, and `bevformer_v2` cannot be traced at all: the number of BEV cells per camera is computed as a Python `int`. Measuring the detector's CPU speed on 2027-01-01 needed a patched copy of the model that was valid for one camera rig only. Nothing tells the author of a new component that it cannot be exported.

## Goals
- `make export ARGS="ckpt=<path>"` writes a correct ONNX file for any checkpoint this repo can train.
- One ONNX file works for any camera calibration.
- A component or experiment that cannot be exported fails the tests.

## Non-goals
- CoreML for detectors. See the design: several operations are missing in the converter, and it has no sizes that depend on the data.
- Streaming export that takes the previous BEV map as an input. It should save about half of the time with one history frame, but it changes the model's interface. Follow-up.
- Dynamic batch or image sizes, quantization, TensorRT, and faster inference.
- Writing an ONNX file at the end of every training run (Q1).

## Users and stories
### S1: Export any checkpoint
As a deployment engineer, I want the same export command for students and detectors, so that I can run either outside PyTorch.

**Acceptance criteria**
- AC1.1: Given a detector checkpoint (`bevformer_v2` or `ipm`, with or without history), when `cli.export format=onnx` runs, then it writes one ONNX file whose outputs match PyTorch within 1e-3 under onnxruntime.
- AC1.2: Given that file, when it runs with a calibration other than the one it was traced with, including one where a camera sees more cells or none, then its outputs still match PyTorch within 1e-3.
- AC1.3: Given a detector, then the inputs are `image` and `ego2img`, plus `ego_motion` and `history_valid` with history. The outputs are `detect_3d.scores` `[1,Q,classes]` in 0 to 1 and `detect_3d.boxes` `[1,Q,9]` in meters, radians and m/s, as in `core/boxes.py`.
- AC1.4: Given a detector with `tasks.perspective`, when it is exported, then that head is not in the file, because it is only for training.
- AC1.5: Given a distilled student, when it is exported to ONNX or CoreML, then the input and output names, shapes and limits are those of today.
- AC1.6: Given a detector and `format=coreml`, when export runs, then it fails before writing anything, and the message names `format=onnx`.

### S2: Models stay exportable
As an ML engineer, I want the tests to tell me when my new part cannot be exported, so that I find out before training it.

**Acceptance criteria**
- AC2.1: Given every registered neck, BEV encoder, temporal fusion and detection head, when the contract tests run, then each one is exported to ONNX and matches PyTorch. A new component is included through its required `CASES` entry.
- AC2.2: Given every file in `configs/experiment/`, when the tests run, then its model, at a reduced size, is exported. A new file is included without editing the test.
- AC2.3: Given the same inputs, then the cell lookup of `bevformer_v2` gives bit-identical cells before and after this change, on CPU and MPS. Trained checkpoints load and score as before.

## Non-functional requirements
| Area | Requirement |
|---|---|
| Accuracy | At most 1e-3 absolute error on every output, as for students today |
| Performance | Training steps are not slower. The export tests add at most 30 s to `make test` with 4 workers |
| Security | No new dependency; checkpoints still load with `weights_only=True` |

## Constraints
- Replaces AC5.5 of spec 36 ("detector export is not supported yet") and its test TC44.

## Open questions
| # | Question | Recommendation | Owner |
|---|---|---|---|
| Q1 | Does "by default" also mean that each training run writes an ONNX file? | No. The model is always exportable, and export stays one command. Writing the file from `cli.train` can be added later without changing this design | @claudiu-decean |
| Q2 | Should the detector return decoded boxes and scores, or the raw output of its last layer? | Decoded, so that users need none of our code | @claudiu-decean |
| Q3 | Is ONNX alone enough for detectors? | Yes for now | @claudiu-decean |
