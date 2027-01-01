# Status: 0001 omni-vision PoC

- **Track:** Greenfield → Full (epic + sub-issues)
- **Current phase:** Done
- **Owner:** @claudiu-decean / agent: Claude Code
- **Spec:** ./spec.md · **Design:** ./design.md · **Test plan:** ./test-plan.md · **Tasks:** ./tasks.md
- **Issue:** https://github.com/claudiu-decean/omni_vision/issues/2
- **Branch:** one per sub-issue, `feat/<n>-<slug>`
- **PRs merged:** #14 (T1), #19–#21 (T2), #22 (plan rev 2), #23 (T3), #24 (plan rev 3), #25 (T4), #26 (T8), #27–#28 (T5), #29 and #31 (T6), #30 (MPS precision), #32 (T9), #33 (T7)

## Gate log
| Date | Phase | Result | Evidence |
|---|---|---|---|
| 2026-12-30 | Greenfield scaffold | green | `make lint typecheck test build` passed locally (py3.12.16); `ci` run 52731511931 passed on `main` |
| 2026-12-30 | Specify | approved by @claudiu-decean | in-session approval; Q1–Q4 resolved (ViT-B, 448×256, 32 GB → MPS batch 16, cloud GPU later) |
| 2026-12-30 | Issue | created | epic #2, sub-issues #3–#12 linked through the sub-issues API |
| 2026-12-30 | Design | approved by @claudiu-decean | design.md; ADR-0002..0004 Accepted |
| 2026-12-30 | Test plan | written | 59 test cases; every AC has ≥1 TC; boundary ACs have integration TCs |
| 2026-12-30 | Plan | written | tasks.md T1–T10 refined into TDD steps with TC IDs |
| 2026-12-30 | Build T1 (#3) | green | `make lint typecheck test build`: 34 passed, coverage 100%, wheel ships configs |
| 2026-12-30 | Self-verify T1 | green | pip-audit (setuptools floor; Pillow CVE ignored, tracked in #13), Semgrep clean after the cooldown fix, dependency-review allowlist |
| 2026-12-30 | PR review #14 | resolved | reviewer: request changes (1 Blocker, 3 Major) → all fixed → re-review resolved; 10/10 checks green at 1c24898 |
| 2026-12-30 | Build T2 (#4) | green | #19, #20, #21 squash-merged; 120 tests, coverage 99%; `ci` run 52759505370 green on `main` at 3e68b3e. Scanner fixes on #20: DataLoader `pin_memory` (Semgrep), side-effect and cyclic imports (CodeQL) resolved with `omni_vision.components`. No agent review on #19–#21 |
| 2026-12-30 | Plan rev 2 (T3–T10) | proposed | design.md "Revision 2" (D1–D9, new dependencies); tasks.md T3–T10 with test-case IDs; TC60 added; TC52 green. Awaiting approval |
| 2026-12-30 | Plan rev 2 approval | approved by @claudiu-decean | in-session approval of design Revision 2 and the new dependencies (transformers, mlflow, wandb extra, export extra); #22 merged |
| 2026-12-30 | Build T3 (#5) | green | `make lint typecheck test build`: 136 passed, coverage 99%; Semgrep clean. TC27 on the M6 MPS: 5 steps at 16-mixed, no ops fell back to CPU (tiny student and teachers) |
| 2026-12-30 | Plan rev 3 (T4–T10) | proposed | design.md "Revision 3" (D10–D16) from a code review and spikes: dependencies resolve and audit clean, ONNX parity 3.3e-6, CoreML fp16 misses the absolute 1e-2 limit. TC61–TC63 added |
| 2026-12-30 | Plan rev 3 approval | approved by @claudiu-decean | in-session approval of D10–D16 and the AC8.2 change (fp16: 2% relative; fp32: 1e-2 absolute) |
| 2026-12-30 | Build T4 (#6) | green, one check open | `make lint typecheck test build audit` green: 145 passed, coverage 99%. TC55 for real SigLIP2 passed; a 5-step MPS run (16-mixed) with real SigLIP2 completed. TC55 for DINOv3 was skipped: no HF access yet, and the gated-access error was confirmed against the real repo. nuScenes-mini is in `data/nuscenes` |
| 2026-12-30 | Build T5.1, T5.2, T5.4 (#7) | green | nuScenes reader, transforms and download script. On the real `v1.0-mini`: 1944 train and 480 val images, split by scene, 448×256 batches |
| 2026-12-30 | Build T5.3 (#7) | green | `image_folder` dataset and `waymo` stub; #7 complete |
| 2026-12-30 | Build T8 (#10) | green | 158 tests passed, coverage 99%. CLI on a real-size `convnext_tiny` student trained for 5 steps with SigLIP2: ONNX abs 2.9e-6; CoreML fp16 rel 0.97% (limit 2%); CoreML fp32 abs 9.2e-6 |
| 2026-12-30 | Build T6.1, T6.2 (#8) | green | MLflow and W&B loggers, redaction, best and last checkpoints, resume. Real CLI runs passed with MLflow (SQLite) and with W&B 0.32 offline. TC37 waits for the PCA image (T6.4) |
| 2026-12-30 | Fix: MPS precision | green | AC4.1 changed to `32-true` on MPS, approved by @claudiu-decean (design D17). The earlier 16-bit MPS runs in this log (T3, T4) checked only that training ran, not that weights stayed finite; TC27 now checks that |
| 2026-12-30 | Build T6.3, T6.4 (#8) | green | Student EMA, PCA images and the loss guard. A 300-step run on real nuScenes images with SigLIP2 wrote PCA images and both checkpoints. The MPS smoke test passed in 12 of 12 fresh processes; #8 complete |
| 2026-12-30 | Build T9 (#11) | green | Teacher cache. Real nuScenes-mini with SigLIP2 on the M6: 2424 images cached in 96 s (1.6 GB); training at batch 16 rose from 12.1 to 16.4 img/s. Offline and online losses agree within 1e-3 in TC50 |
| 2026-12-30 | Build T7 (#9) | green | Eval CLI, zero-shot and PCA. On a real 300-step student (SigLIP2 only, 480 val images, EMA weights): summary cosine 0.919, dense cosine 0.672. The two default val scenes are both at night: SigLIP2 labels 479 of 480 images "night", so day/night agreement says little on this split |
| 2026-12-30 | Build T10.1, T10.2 (#12) | green | `make train-poc`, README, cloud GPU script and runbook (not run on NVIDIA hardware). TC59: the last CI build jobs took 115–159 s (limit 5 min) |
| 2026-12-30 | Verify T10.3 (#12) | open | Rehearsal of TC26 **without DINOv3**: `make train-poc` on the M6 with real nuScenes-mini and SigLIP2, 1 epoch (122 steps, batch 16, `32-true`) in 208 s, 12.1 img/s, 5.2 GB. Train loss 1.52 → 0.53, val loss 0.49, no unsupported-operation errors or NaN weights. Eval and ONNX export then ran on its checkpoint (summary cosine 0.904, dense 0.622; ONNX abs 1.2e-5). TC26 still needs a run with both teachers. TC53: the ruleset requires `ci`, `analyze (python)`, `dependency-review`, `gitleaks` and `conventional-title`, but not Semgrep, which AC10.2 expects |
| 2026-12-30 | TC53 (AC10.2) | green | The `protect-main` ruleset now also requires the `semgrep` check, approved by @claudiu-decean. The job is skipped on Dependabot PRs, which GitHub counts as passing |
| 2026-12-31 | TC26 (AC4.4) | green | `experiment=poc_distill` with DINOv3 and SigLIP2 on the M6 and the real nuScenes-mini, 1 epoch (122 steps) in 365 s, without errors. Val loss 1.319 (DINOv3 0.836, SigLIP2 0.483). Cosine similarity with DINOv3: summary 0.551, dense 0.712; with SigLIP2: 0.908 and 0.624 |
| 2027-01-01 | TC55 (AC10.3) | green | `pytest -m network`: the real DINOv3 and SigLIP2 load and give the expected shapes, 3 passed. #12 and the epic #2 are complete |

## Decisions
- 2026-12-30: One inline Semgrep exception, `pickles-in-pytorch` in `training/checkpoint.py`, approved by @claudiu-decean: the rule flags every `torch.load`, and this call uses `weights_only=True`.
- 2026-12-30: Public repo `claudiu-decean/omni_vision`. The `main` ruleset requires a PR, linear history and the checks `ci`, `analyze (python)`, `dependency-review`, `gitleaks` and `conventional-title`, with **0 required approvals** because the owner is the only maintainer (user's choice).
- 2026-12-30: Python pinned to 3.12 (`.python-version`, `requires-python <3.14`) because PyTorch wheels lag new Python versions.
- 2026-12-30: The stack-coverage check was skipped because `meta-stack-skill` and `stack-python` are not installed. The factory python template was followed instead.

- 2026-12-30: The offline/online switch is `teacher_provider.mode`, not `teachers.mode`, because `teachers` is a dict of named teachers. Spec AC9.2 is updated to match.
- 2026-12-30: torch comes through uv extras `cpu` (default) or `cu132` on Linux (cu128 stops at torch 2.11; both extras pin torch 2.16.*). macOS uses the PyPI wheel (MPS). CI installs the CPU wheel.

- 2026-12-30: PR #14 review fixes. Makefile `RUN := uv run --extra $(TORCH)`. CUDA extra is now `cu132`; omegaconf is capped below 2.4. Registry errors carry the config path, nested `_target_` keys are rejected, and configs are converted to plain containers. `validate()` and `active_teachers()` added. All trainer options share the same keys and carry `batch_size`.

- 2026-12-30: Built-in components register through `omni_vision.components`; `core.registry` knows none (CodeQL: unused and cyclic imports).
- 2026-12-30: From T3 on, one PR at a time from `main` (no stacked PRs); T2's stacked PRs needed retargets after each squash merge.
- 2026-12-30: Dependabot ignores `omegaconf>=2.4` and `hydra-core>=1.4` until a stable Hydra 1.4 (#17, #18).

## Open questions / risks
- See spec Q1–Q4.
- Risk: DINOv3 is gated, so CI must never download it (tiny random teachers in tests).

## Follow-ups (out of scope)
- Release PR #15 gets no checks: release-please opens it with `GITHUB_TOKEN`. Needs a PAT or GitHub App token in `.github/workflows/` (needs approval).
- A real CUDA verification run on a cloud GPU (AC4.1 for CUDA).
- Detection and planning heads, a lidar encoder and a Waymo loader go in later specs.
