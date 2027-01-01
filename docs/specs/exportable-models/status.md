# Status (draft): Every model exports to ONNX by default

- **Track:** one issue, four PRs
- **Current phase:** waiting for approval of the spec and design
- **Owner:** @claudiu-decean / agent: Claude Code
- **Spec:** ./spec.md · **Design:** ./design.md · **Test plan:** ./test-plan.md · **Tasks:** ./tasks.md
- **Issue:** (after approval)

## Gate log
| Date | Phase | Result | Evidence |
|---|---|---|---|
| 2027-01-01 | Specify, Design, Test plan, Plan | drafted | Written together, because `/plan` was requested before a spec existed |

## Follow-ups (out of scope)
- Streaming export with the previous BEV map as an input. With one history frame, the model computes that frame again on each call, which doubles the time (1.6 s against 3.2 s on the M6 CPU).
- Detectors in CoreML; static shapes.
