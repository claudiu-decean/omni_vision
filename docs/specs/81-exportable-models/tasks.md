# Tasks: Every model exports to ONNX and CoreML by default

Spec: ./spec.md · Design: ./design.md · Test plan: ./test-plan.md
Verify command (all tasks): `make lint typecheck test`, on a Mac, because CI does not run the CoreML tests. Each `## T<n>` is one PR of under about 400 changed lines.

**Order:** T1 → T2 → T3 → T4 → T5. T1 comes first because it touches the training code.
**Gate:** no issue or code before the spec and design are approved.
**Where:** every task in its own worktree (`gh_flow.py branch ... --worktree`). The main checkout is used by training runs and other sessions.

## T1: The model code can be exported (covers AC2.1, AC2.3)
- Depends on: none
### T1.1 Lookup
- [x] Failing test: TC3. Only `bevformer_v2` should fail. Add TC1 and TC2, which hold a copy of the earlier lookup.
- [x] Implement D1 in `models/bev/bevformer.py`.
### T1.2 Forms that CoreML accepts
- [x] Add TC17, with copies of the earlier code. Implement D5 in `models/bev/{deformable,ipm,sampling,temporal}.py`.
- [x] Verify: all existing detector tests pass unchanged, and a trained checkpoint gives the same outputs.

## T2: `cli.export` accepts detectors, in ONNX (covers AC1.1–AC1.5)
- Depends on: T1
### T2.1 Example cameras
- [x] Move the camera ring to `core/geometry.camera_ring`; `synthetic_multiview` uses it. Its existing tests stay green.
### T2.2 Task outputs
- [x] Failing tests: TC4, TC5. Implement D2 in `tasks/{base,detect_3d,perspective_3d}.py`.
### T2.3 Exporter
- [x] Failing tests: TC6, TC7, TC8, TC11, TC12. Implement D3 in `models/omni.py`, `export/{wrapper,onnx}.py`, `cli/export.py`. TC9 stays green.

## T3: Detectors in CoreML (covers AC1.6, AC1.7, AC2.1)
- Depends on: T2
- [x] Failing tests: TC16, TC18, TC19, TC10. Show that TC18 fails with the 4-D softmax.
- [x] Implement `static_shapes`, the operation names, and parity on both sets of compute units in `models/bev/{base,bevformer}.py` and `export/coreml.py`; `precision: null` in `configs/export.yaml` and `cli/export.py`.
- [x] Mark AC5.5 and TC44 of spec 36 as replaced by this spec (T2 already accepts detectors in ONNX).
- [x] The review of #87 could not reproduce the softmax fault with one attention alone: TC18 may need the full-size setup.

## T4: Every experiment is tested (covers AC2.2)
- Depends on: T2
- [x] Add TC13. It should pass at once, so first show that it fails with `int()` put back into the lookup.
- [ ] Measure the time of `make test` (TC15), in T5. Shrink the models if it grows by more than 30 s.

## T5: Verify all ACs end-to-end and update docs
- Depends on: T3, T4
- [ ] TC14 with the real configs and a trained detector, in both formats; TC15. Record both in `status.md`.
- [ ] Say in the export docs that the file needs the cameras in training order and training preprocessing, and how `ego2img` changes with a resize.
- [ ] State in the export docs that `history_valid` is bool in ONNX and int32 (0 or 1) in CoreML.
- [ ] Delete the copies of the earlier code in `tests/unit/test_bev_rewrites.py`; keep the lookup test.
- [ ] Docs: `README.md` (export a detector), `AGENTS.md` (remove "detectors cannot be exported yet"), `docs/add-a-component.md` (the export rules).

## Coverage check
| AC / NFR | Tasks | Test cases |
|---|---|---|
| AC1.1–AC1.5 | T2 | TC4–TC9, TC11, TC12 |
| AC1.6, AC1.7 | T3 | TC10, TC18, TC19 |
| AC2.1 | T1, T3 | TC3, TC16 |
| AC2.2 | T4 | TC13 |
| AC2.3 | T1 | TC1, TC2, TC17 |
| NFRs | T4, T5 | TC14, TC15 |
