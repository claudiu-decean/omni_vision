# Design (draft): Every model exports to ONNX by default

- **Spec:** ./spec.md · **Status:** Draft, needs approval · **Date:** 2027-01-01
- **ADR:** [0007 Components must export to ONNX](../../adr/0007-components-must-export-to-onnx.md)

## Context
| Today | Effect | Change |
|---|---|---|
| `SeenQueries.find` uses `int(hit.sum(1).max())` | `torch.export` stops: the value depends on the data | D1 |
| It also uses a stable `argsort` | No ONNX translation exists | D1 |
| `ExportWrapper` takes one image and reads `summary` and `dense` | Fits distillation tasks only | D2, D3 |
| `perspective_3d` is an ordinary task | It would be exported, although it is only for training | D2 |
| `cli.export` refuses a `bev_encoder` | No detector export | D3 |

Everything else in both detectors already exports.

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
| What does a test cost? | 6-8 s to export a tiny two-frame detector and load it |
| CoreML? | Fails for both encoders on `__and__`. With that replaced, it fails on `where.ScalarOther` (`ipm`) and `sym_max` (`bevformer_v2`) |

## Options considered
How many cells per camera the exported attention gets:

| Option | Pros | Cons | Risk | Effort |
|---|---|---|---|---|
| **A. Size from the data**, as in training | Right for any calibration; one code path for training and export; 1.8 s | A dynamic shape in the graph, which CoreML and some accelerators refuse | Low | S |
| B. All cells, always | Static shapes | 2.15 s instead of 1.8 s on the small model. The large model would attend to 40,000 cells instead of 10,009. Needs a second path, or training gets slower and larger | Low | S |
| C. Size fixed at export | Static and fast | Drops cells without an error when a camera moves or the rig changes | **High** | S |

**Decision: A.** It is the only one that is both correct for every rig and identical to training. C is what the speed measurement used, and is the reason not to ship it. If a target needs static shapes, B can be added later as an export option.

## Architecture
```mermaid
flowchart LR
  CK[(checkpoint)] --> LS[load_student]
  LS --> W[ExportWrapper<br/>inputs of the model, outputs of the tasks]
  LS --> EX[example_inputs<br/>two camera rigs]
  EX -->|first| T[torch.export, ONNX]
  W --> T --> F[(model.onnx)]
  F --> P{parity on both<br/>within 1e-3}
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
The signature, shapes and values of `SeenQueries` do not change.

### D2. What a task exports (`tasks/base.py`)
```python
class Task(nn.Module):
    training_only: bool = False      # True: left out of an exported model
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
- The model is traced with the first example. **Parity is checked on two**: the second has other images, another rig, and no valid history. This catches any value that tracing has fixed.
- Tracing runs under `torch.no_grad()`, and only the exported heads run.
- The batch size is 1 and the image size is that of training, as today.

### D4. Tests that keep it true
- `tests/contracts/`: one export test over `CASES` for `neck`, `bev_encoder`, `temporal` and `head`. It names the component that fails.
- `tests/integration/test_export.py`: one test over `configs/experiment/*.yaml`, found by listing the folder, with overrides that shrink the model.

## Data model
No change to checkpoints or configs. Older detector checkpoints export too.

## Error handling and edge cases
| Case | Behavior |
|---|---|
| Detector with `format=coreml` | `ConfigError` before conversion; suggests `format=onnx` |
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
| AC1.6 | integration | Replaces TC44 of spec 36 |
| AC2.1, AC2.2 | contract, integration | D4 |
| AC2.3 | unit, `mps` | Against a copy of the earlier lookup in the test |

## Rollout and rollback
Two code PRs. The first (D1) changes the training code but not its results, and can be reverted alone. The second only adds to the export command. No migration.

## Risks and open questions
| Risk | Mitigation |
|---|---|
| A trained large model exceeds 1e-3 | It was at 4.6e-4 with random weights. T4 measures it; if needed, use a relative limit for boxes instead of a looser absolute one |
| A torch update changes the handling of data-dependent sizes | The tests of D4 run on every PR, and torch is pinned to one minor version |
| Longer CI: pytest already took 5:44 in #78 | Tiny models; at most 30 s more with 4 workers, measured in T3 |
| ONNX is slower than PyTorch on the M6 (1.6 s against 0.8 s for the small model, one frame) | Out of scope; recorded so that nobody expects a speed-up |

The open questions are in the spec.
