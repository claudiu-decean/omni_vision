# Tasks (draft): Every model exports to ONNX by default

Spec: ./spec.md · Design: ./design.md · Test plan: ./test-plan.md
Verify command (all tasks): `make lint typecheck test`. Each `## T<n>` is one PR of under about 400 changed lines.

**Order:** T1 → T2 → T3 → T4. T1 comes first because it touches the training code.
**Gate:** no issue, branch or code before the spec and design are approved.
**Before T1:** #79 should be merged. Work in a separate worktree while a training run uses the main one.

## T1: The BEV lookup can be traced (covers AC2.1, AC2.3)
- Depends on: none
### T1.1 Lookup
- [ ] Write failing tests: TC3 for the four groups. Only `bevformer_v2` should fail.
- [ ] Add TC1 and TC2, which hold a copy of the earlier lookup and pass before and after the change.
- [ ] Implement D1 in `models/bev/bevformer.py`.
- [ ] Verify: all pass; the existing tests of `bevformer_v2` are unchanged.

## T2: `cli.export` accepts detectors (covers AC1.1–AC1.6)
- Depends on: T1
### T2.1 Example cameras
- [ ] Move the camera ring to `core/geometry.camera_ring`; `synthetic_multiview` uses it. Its existing tests stay green. Files: `core/geometry.py`, `data/synthetic_multiview.py`.
### T2.2 Task outputs
- [ ] Failing tests: TC4, TC5. Implement D2 in `tasks/base.py`, `tasks/detect_3d.py`, `tasks/perspective_3d.py`.
### T2.3 Exporter
- [ ] Failing tests: TC6, TC7, TC8, TC11, TC12. Implement D3 in `export/wrapper.py`, `export/onnx.py`, `export/coreml.py`, `cli/export.py`. TC9 stays green.
### T2.4 CoreML message
- [ ] Replace TC44 of spec 36 with TC10, and mark AC5.5 there as replaced by this spec. Files: `cli/export.py`, `tests/integration/test_eval_detector.py`, `docs/specs/36-bevformer-pipeline/{spec,test-plan}.md`.

## T3: Every experiment is tested (covers AC2.2)
- Depends on: T2
- [ ] Add TC13. It should pass at once, so first show that it fails with `int()` put back into the lookup.
- [ ] Measure the time of `make test` (TC15). Shrink the models if it grows by more than 30 s.

## T4: Verify all ACs end-to-end and update docs
- Depends on: T3
- [ ] TC14 with the real configs and a trained detector checkpoint; TC15. Record both in `status.md`.
- [ ] Docs: `README.md` (export a detector), `AGENTS.md` (remove "detectors cannot be exported yet"), `docs/add-a-component.md` (the export rule and what to avoid), ADR-0007 to Accepted.

## Coverage check
| AC / NFR | Tasks | Test cases |
|---|---|---|
| AC1.1–AC1.6 | T2 | TC4–TC12 |
| AC2.1, AC2.3 | T1 | TC1–TC3 |
| AC2.2 | T3 | TC13 |
| NFRs | T3, T4 | TC14, TC15 |
