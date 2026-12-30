# Status: 36 Staged pipeline with BEVFormer v2

- **Track:** Full (epic + sub-issues)
- **Current phase:** Build T1
- **Owner:** @claudiu-decean / agent: Claude Code
- **Spec:** ./spec.md · **Design:** ./design.md · **Test plan:** ./test-plan.md · **Tasks:** ./tasks.md
- **Issue:** https://github.com/claudiu-decean/omni_vision/issues/36
- **Branch:** one per sub-issue, `feat/<n>-<slug>`

## Gate log
| Date | Phase | Result | Evidence |
|---|---|---|---|
| 2026-12-30 | Specify | approved by @claudiu-decean | in-session approval; Q1–Q4 resolved |
| 2026-12-30 | Design | approved by @claudiu-decean | in-session approval, including `scipy`; ADR-0005 and ADR-0006 Accepted |
| 2026-12-30 | Test plan, Plan | drafted | test-plan.md, tasks.md |

## Decisions
- 2026-12-30: BEVFormer v2, not v1 (requested by @claudiu-decean).
- 2026-12-30: The spec, design, test plan and tasks were drafted together, because `/plan` was requested before a spec existed. Both were approved before any issue, branch or code.

## Open questions / risks
- See the risks in design.md.

## Follow-ups (out of scope)
- Two-stage object queries from the paper (skipped by @claudiu-decean for now), Group DETR, future frames, image- and BEV-space augmentation, detector export.
- A full nuScenes run on a cloud GPU.
