# Status: Every model exports to ONNX and CoreML by default

- **Track:** epic + sub-issues, one PR each
- **Current phase:** Build T4
- **Owner:** @claudiu-decean / agent: Claude Code
- **Spec:** ./spec.md · **Design:** ./design.md · **Test plan:** ./test-plan.md · **Tasks:** ./tasks.md
- **Issue:** https://github.com/claudiu-decean/omni_vision/issues/81
- **Branch:** `feat/85-every-model-exports-to-onnx-and-coreml-b` (T4; T1 to T3 merged as #87, #92, #93)
- **Worktree:** `../omni_vision.worktrees/exportable-models`

## Gate log
| Date | Phase | Result | Evidence |
|---|---|---|---|
| 2027-01-01 | Specify, Design, Test plan, Plan | drafted | Written together, because `/plan` was requested before a spec existed |
| 2027-01-01 | Design | extended to CoreML (requested by @claudiu-decean) | Prototype with the trained detector `full47`: fp32 within 3.4e-5 of PyTorch on all compute units |
| 2027-01-01 | Specify, Design | approved by @claudiu-decean | in-session approval, including fp32 only for detectors and replacing AC5.5 of spec 36 |
| 2027-01-01 | Build T1 | green | `make lint typecheck test`: 895 passed. Before the change, only `bevformer_v2` failed TC3. The trained detector `full47` gives bit-identical outputs on four real samples and one changed rig |
| 2027-01-01 | Build T2 | green | 916 tests passed. `full47` exports with `cli.export`: parity 7e-7 on scores, 1.5e-5 on boxes, on two rigs |
| 2027-01-01 | Build T3 | green | CoreML for detectors. A 4-D softmax, put back, fails TC18 with an error of 0.8 |
| 2027-01-01 | Build T4 | green | Every experiment exports. With the old `int()` lookup the BEVFormer ones fail. The test takes 23 s in one process; `make test` times are part of TC15 |

## Follow-ups (out of scope)
- Streaming export with the previous BEV map as an input. With one history frame, the model computes that frame again on each call, which doubles the time (1.6 s against 3.2 s on the M6 CPU).
- Half precision and the Neural Engine for detectors.
- The export leaves out extra modalities without an error: https://github.com/claudiu-decean/omni_vision/issues/95
- A macOS job in CI, so that the CoreML tests run on every PR.
- Report the CPU softmax fault to Apple.
