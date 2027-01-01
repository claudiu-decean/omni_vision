# Design: Every model exports to ONNX and CoreML by default

- **Spec:** ./spec.md · **Status:** Approved (2027-01-01, @claudiu-decean) · **Date:** 2027-01-01
- **ADR:** [0007 Components must be exportable](../../adr/0007-components-must-be-exportable.md)

## Context
| Today | Effect | Change |
|---|---|---|
| `SeenQueries.find` uses `int(hit.sum(1).max())` | `torch.export` stops: the value depends on the data | D1 |
| It also uses a stable `argsort` | No ONNX translation exists | D1 |
| `ExportWrapper` takes one image and reads `summary` and `dense` | Fits distillation tasks only | D2, D3 |
| `perspective_3d` is an ordinary task | It would be exported, although it is only for training | D2 |
| `cli.export` refuses a `bev_encoder` | No detector export | D3 |
| Tensors with 6 and 7 dimensions: the input images and `DeformableAttention` | CoreML allows at most 5 | D3, D5 |
| `new_zeros(())`, `1 / integer tensor`, `clamp` with tensor limits | The CoreML converter fails on them | D5 |
| A 4-D `softmax` in `DeformableAttention` | **CoreML gives wrong values on the CPU, without an error** | D5 |

For ONNX, D1 to D3 are enough.

## What the checks showed
Run on 2027-01-01 on the Apple M6 CPU (torch 2.16, onnxruntime 1.32) with random weights. `bevformer_v2_small` used a real nuScenes calibration at 448x800. A training run was active, so read the times as rough.

| Question | Result |
|---|---|
| Does `bevformer_v2` export unchanged? | No: `GuardOnDataDependentSymNode` |
| Does it with D1? | Yes, with one and with two frames. Largest error 1.5e-5 |
| Is one file right for another calibration? | Yes: traced with 626 cells per camera, run with 876, error 1.5e-5. Also when no camera sees any cell (tiny model) |
| Are the cells the same as before? | Bit-identical on CPU and MPS |
| Does `ipm` export unchanged? | Yes, error 1.5e-5 |
| Do decoded scores and boxes export? | Yes, error 8e-6 (tiny model) |
| Does the large model stay within 1e-3? | Yes, but with less room: 4.6e-4 on the logits before the sigmoid, in a variant with a fixed cell count |
| What does a test cost? | 6-8 s to export a tiny two-frame detector to ONNX and load it |
| Do the rewrites of D5 change the model? | No: bit-identical on five real inputs with the trained detector |

Then with a **trained** detector (`full47`, two frames, 448x800) on four real samples and one changed camera rig, in CoreML on macOS 27.2. "Center" is the largest shift of a box with a score above 0.3.

| Precision | Compute units | Largest box error | Center | Time |
|---|---|---|---|---|
| **fp32** | CPU | 3.4e-5 | 0 | 2.6 s |
| **fp32** | CPU and GPU, or all | 3.1e-5 | 0 | **0.42 s** |
| fp16 for the heavy layers only | CPU and GPU | 0.08 | 1.6 cm | 0.28 to 0.61 s |
| fp16 | CPU and GPU | 0.07 | 4.1 cm | 0.24 to 0.53 s |
| fp16 | CPU | 0.12 | 8.7 cm | 2.7 s |
| fp16 | all | cannot be loaded | | |
| fp16 | CPU and Neural Engine | 0.25 | 2.7 cm | 11.7 s (before the softmax fix) |

The same detector as ONNX: largest error 6.8e-5, 3.7 s on the CPU.

**The wrong softmax.** Before D5, fp32 on the CPU moved confident boxes by up to 0.56 m while the GPU was exact. Splitting the model led to one pattern: a 4-D `softmax` after a linear layer, next to a second linear layer on the same input. Each part alone is right, and a 3-D `softmax` is right too. The first trials had missed it: they ran a tiny model, and only with all compute units.

## Options considered
How many cells per camera the exported attention gets:

| Option | Pros | Cons | Risk | Effort |
|---|---|---|---|---|
| **A. Size from the data**, as in training | Right for any calibration; one code path for training and export; 1.8 s | A dynamic shape in the graph, which CoreML and some accelerators refuse | Low | S |
| B. All cells, always | Static shapes | 2.15 s instead of 1.8 s on the small model. The large model would attend to 40,000 cells instead of 10,009. Needs a second path, or training gets slower and larger | Low | S |
| C. Size fixed at export | Static and fast | Drops cells without an error when a camera moves or the rig changes | **High** | S |

**Decision: A for training and ONNX, B for CoreML**, which needs fixed sizes. Both are right for every rig, and B gave bit-identical outputs in all five cases. C is what the speed measurement used, and is the reason not to ship it.

Precision of a CoreML detector: **fp32 only.** The gain of fp16 is at most 0.2 s on the GPU, against box errors of centimeters and a model that cannot always be loaded. It can be added once a target needs it.

## Architecture
```mermaid
flowchart LR
  CK[(checkpoint)] --> LS[load_student]
  LS --> W[ExportWrapper<br/>inputs of the model, outputs of the tasks]
  LS --> EX[example_inputs<br/>two camera rigs]
  EX -->|first| T[torch.export,<br/>then ONNX or CoreML]
  W --> T --> F[(.onnx or .mlpackage)]
  F --> P{parity on both, within 1e-3<br/>CoreML: on the CPU and on all units}
  EX -->|both| P
```

## Interfaces
### D1. Cell lookup (`models/bev/bevformer.py`)
```python
q = hit.shape[1]
# Seen cells first, then by number. The keys are unique, so no stable sort is needed.
key = hit.int() * q - torch.arange(q, device=hit.device, dtype=torch.int32)
length = torch.sym_max(1, hit.sum(1).max().item())  # unlike int(), it can be traced
index = key.argsort(dim=1, descending=True)[:, :length]
```
The shapes and values of `SeenQueries` do not change. `find(..., all_cells=True)` returns all cells in their order instead. `BevEncoder` gets `static_shapes: bool = False`, which the CoreML exporter turns on for its copy of the model; `bevformer_v2` passes it on, and `ipm` needs nothing.

### D2. What a task exports (`tasks/base.py`)
```python
class Task(nn.Module):
    training_only: bool = False      # True: left out of an exported model
    export_angles: Mapping[str, int] = {}   # output name -> column that holds an angle
    def export_outputs(self, out: TaskOutput) -> dict[str, Tensor]:
        """What an exported model returns for this task. Default: all outputs."""
        return dict(out)
```
| Task | Behavior |
|---|---|
| `distill_feature` | The default, so `<task>.summary` and `<task>.dense` stay |
| `detect_3d` | Last layer: `scores = logits.sigmoid()`, `boxes = decode_boxes(boxes)`. No top-k: the caller chooses a threshold |
| `perspective_3d` | `training_only = True` |

A task that does not derive from `Task` is allowed today (`DuckTask` in the tests), so the exporter falls back to these defaults for it, and the `TASK` contract stays as it is.

### D3. Exporter (`export/`, `cli/export.py`)
```python
class ExportWrapper(nn.Module):      # input_names, output_names; forward(*inputs) -> tuple
def example_inputs(student: LoadedStudent, seed: int) -> dict[str, Tensor]
def export_onnx(wrapper, examples: Sequence[dict[str, Tensor]], path) -> dict[str, Parity]
```
- The input names follow from the model: `image`; `ego2img` with a `bev_encoder`; `ego_motion` and `history_valid` with `temporal`.
- Cameras for the examples: the ring of `synthetic_multiview` moves to `core/geometry.camera_ring(count, image_size)`, used by both. Export needs no dataset.
- The model is traced with the first example. **Parity is checked on three**: the others have other images, another rig and another motion; one has no valid history. This catches any value that tracing has fixed.
- Tracing runs under `torch.no_grad()`, and only the exported heads run.
- Detectors take one sample without a batch axis, so the images have 5 dimensions. `OmniModel` splits the frames in one place, which both the batched path and the export use.
- The image size is that of training, as today.

### D4. Tests that keep it true
- `tests/contracts/`: one export test over `CASES` for `neck`, `bev_encoder`, `temporal` and `head`. It names the component that fails.
- `tests/integration/test_export.py`: one test over `configs/experiment/*.yaml`, found by listing the folder, with overrides that shrink the model.

### D5. Code that CoreML can convert
Same results, other form:
| Where | Change |
|---|---|
| `DeformableAttention.forward` | At most 5 dimensions; `softmax` on `[B, Q*heads, n]`, with a comment that names the CoreML fault |
| `DeformableAttention.forward`, `IpmEncoder.lift` | Add up the levels from the first one instead of from `new_zeros(())` |
| `sample_level`, `warp_bev` | Float sizes; `torch.minimum` and `torch.maximum` instead of `clamp` with tensors |

Two operations exist in the converter under another name, so `export/coreml.py` maps them: `__and__` becomes `logical_and` in the exported graph, and `where.ScalarOther` is registered as `where`. This uses the public `register_torch_op`, so authors can keep writing `a & b`.

After conversion, parity is checked with `CPU_ONLY` **and** `ALL`. One of them alone would have missed the wrong softmax.

## Data model
No change to checkpoints or configs. Older detector checkpoints export too.

## Error handling and edge cases
| Case | Behavior |
|---|---|
| Detector with `precision=fp16` | `ConfigError` before conversion. `precision` becomes `null` by default: fp16 for a student, fp32 for a detector |
| Only `training_only` tasks | `ConfigError`: nothing to export |
| Output differs from PyTorch | `ExportParityError`, as today |
| A camera sees no cell | `length` is 1, and the padding is masked, as in training |
| Yaw close to ±pi | A rounding error could flip its sign and fail the parity check. Compare yaw as an angle |

## Security
No new input, dependency or network access. Checkpoints still load with `weights_only=True`. STRIDE: nothing beyond the existing export command.

## Observability
The command logs the input and output names with their shapes, and the error of each output.

## Test approach
| Acceptance criterion | Level | Notes |
|---|---|---|
| AC1.1, AC1.3, AC1.4 | integration | Tiny detector checkpoints, both encoders, with and without history |
| AC1.2 | integration | The traced file on a rig that sees more cells, and on one that sees none |
| AC1.5 | integration | The existing export tests, unchanged |
| AC1.6 | integration, macOS | Both encoders, both compute units |
| AC1.7 | unit | Replaces TC44 of spec 36 |
| AC2.1, AC2.2 | contract, integration | D4 |
| AC2.3 | unit, `mps` | Against copies of the earlier code in the tests |

## Rollout and rollback
The first PR (D1, D5) changes the training code but not its results, and can be reverted alone. The others only add to the export command. No migration.

## Risks and open questions
| Risk | Mitigation |
|---|---|
| A trained large model exceeds 1e-3 | It was at 4.6e-4 with random weights, while the trained small one is at 6.8e-5. T5 measures it |
| The large model in CoreML attends to all 40,000 cells | Not tried yet; T5 measures time and memory |
| CoreML has other faults that we do not know | The parity check runs on every export, on two rigs and two sets of compute units |
| CI runs on Linux, so nothing there runs CoreML | As today: `make test` on a Mac runs these tests. A macOS job would change `.github/workflows/` and is not part of this |
| coremltools 9.0 warns that torch 2.16 is newer than it was tested with | The same check |
| A torch update changes the handling of data-dependent sizes | The tests of D4 run on every PR, and torch is pinned to one minor version |
| Longer CI: pytest already took 5:44 in #78 | Tiny models; at most 30 s more with 4 workers, measured in T3 |
| ONNX is slower than PyTorch on the M6 (1.6 s against 0.8 s for the small model, one frame) | Out of scope; recorded so that nobody expects a speed-up |

The open questions are in the spec.
