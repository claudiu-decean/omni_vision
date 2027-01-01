# Spec 81: Every model exports to ONNX and CoreML by default

- **Status:** Approved (2027-01-01, @claudiu-decean)
- **Author:** Claude (agent) · **Approver:** @claudiu-decean · **Date:** 2027-01-01
- **Issue:** https://github.com/claudiu-decean/omni_vision/issues/81

## Problem
`cli.export` handles only the distilled student. It refuses every detector, and `bevformer_v2` cannot be traced at all: the number of BEV cells per camera is computed as a Python `int`. Measuring the detector's CPU speed on 2027-01-01 needed a patched copy of the model that was valid for one camera rig only. Nothing tells the author of a new component that it cannot be exported.

## Goals
- `make export ARGS="ckpt=<path> format=onnx|coreml"` writes a correct file for any checkpoint this repo can train.
- One exported file works for any camera calibration.
- A component or experiment that cannot be exported fails the tests.

## Non-goals
- Detectors in half precision or on the Neural Engine. See the design: boxes move by up to 9 cm, and CoreML cannot always load the model.
- Streaming export that takes the previous BEV map as an input. It should save about half of the time with one history frame, but it changes the model's interface. Follow-up.
- Dynamic batch or image sizes, quantization, TensorRT, and faster inference.
- Writing an ONNX file at the end of every training run (Q1).

## Users and stories
### S1: Export any checkpoint
As a deployment engineer, I want the same export command for students and detectors, so that I can run either outside PyTorch.

**Acceptance criteria**
- AC1.1: Given a detector checkpoint (`bevformer_v2` or `ipm`, with or without history), when `cli.export format=onnx` runs, then it writes one ONNX file whose outputs match PyTorch within 1e-3 under onnxruntime.
- AC1.2: Given that file, when it runs with a calibration other than the one it was traced with, including one where a camera sees more cells or none, then its outputs still match PyTorch within 1e-3.
- AC1.3: Given a detector, then the inputs are one sample as the datasets give it, without a batch axis: `image` `[T,N,3,H,W]` and `ego2img` `[T,N,4,4]`, plus `ego_motion` and `history_valid` with history. The outputs are `detect_3d.scores` `[Q,classes]` in 0 to 1 and `detect_3d.boxes` `[Q,9]` in meters, radians and m/s, as in `core/boxes.py`. CoreML names use `_` instead of `.`, as today.
- AC1.4: Given a detector with `tasks.perspective`, when it is exported, then that head is not in the file, because it is only for training.
- AC1.5: Given a distilled student, when it is exported to ONNX or CoreML, then the input and output names, shapes and limits are those of today.
- AC1.6: Given a detector and `format=coreml` on macOS, when export runs, then it writes an fp32 `.mlpackage` that meets AC1.1 to AC1.4, both on the CPU alone and with all compute units.
- AC1.7: Given a detector and `precision=fp16`, when export runs, then it fails before converting and says that detectors need fp32. Without `precision`, a student gets fp16 as today and a detector fp32.

### S2: Models stay exportable
As an ML engineer, I want the tests to tell me when my new part cannot be exported, so that I find out before training it.

**Acceptance criteria**
- AC2.1: Given every registered neck, BEV encoder, temporal fusion and detection head, when the contract tests run, then each one is exported to ONNX, and on macOS to CoreML, and matches PyTorch. A new component is included through its required `CASES` entry.
- AC2.2: Given every file in `configs/experiment/`, when the tests run, then its model, at a reduced size, is exported. A new file is included without editing the test.
- AC2.3: Given the same inputs, then every changed part gives bit-identical outputs before and after this change on the CPU, and the cell lookup also on MPS. Trained checkpoints load and score as before.

## Non-functional requirements
| Area | Requirement |
|---|---|
| Accuracy | At most 1e-3 absolute error on every output of an ONNX file or an fp32 CoreML detector. The limits for students do not change |
| Performance | Training steps are not slower. The export tests add at most 30 s to `make test` with 4 workers |
| Security | No new dependency; checkpoints still load with `weights_only=True` |

## Constraints
- Replaces AC5.5 of spec 36 ("detector export is not supported yet") and its test TC44.

## Open questions
| # | Question | Recommendation | Owner |
|---|---|---|---|
| Q1 | (Resolved with the approval) Does "by default" also mean that each training run writes an ONNX file? | No. The model is always exportable, and export stays one command. Writing the file from `cli.train` can be added later without changing this design | @claudiu-decean |
| Q2 | (Resolved with the approval) Should the detector return decoded boxes and scores, or the raw output of its last layer? | Decoded, so that users need none of our code | @claudiu-decean |
| Q3 | ~~Is ONNX alone enough for detectors?~~ | Resolved on 2027-01-01: no, CoreML too | @claudiu-decean |
