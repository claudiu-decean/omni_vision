# Status: 36 Staged pipeline with BEVFormer v2

- **Track:** Full (epic + sub-issues)
- **Current phase:** Build T10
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
| 2026-12-30 | Issue | created | epic #36, sub-issues #37–#47; plan merged in #48 |
| 2026-12-30 | Build T1 (#37) | green | `make lint typecheck test build`: 239 passed, coverage 99%. The first-step distillation loss is unchanged, and a real checkpoint from the PoC rehearsal gives bit-identical outputs |
| 2026-12-30 | PR review #49 | request changes, after the merge | Separate reviewer agent: 0 Blocker, 1 Major, 7 Minor. Distillation confirmed bit-identical. Fixed in #50, except checking `trainer.monitor` names and syncing metrics across GPUs, which move to T7.3 |
| 2026-12-30 | PR review #51 | approved | Four rounds by a separate reviewer agent. It found two regressions in the fixes (`drop_path_rate: 0.0` ignored, eval skipping the modality check), both fixed before the merge |
| 2026-12-30 | Build T2.1–T2.3 (#38) | green | 310 passed, coverage 99%. Class names, all 23 mini categories and yaw-only box corners match nuscenes-devkit 1.2.0, and the reviewer measured at most 4.6e-4 px projection error against it on real data; the official mini split gives 323 train and 81 val samples |
| 2026-12-30 | PR review #52 | approved | Two rounds by a separate reviewer agent; its missing-test finding was fixed before the merge |
| 2026-12-30 | Build T2.4 (#38) | green | `make lint typecheck test build` passed. Against nuscenes-devkit 1.2.0 on 42 real mini samples (1,533 boxes, 1,862 projections): at most 1e-4 px, 4e-6 m, 6e-6 m/s and 2e-7 rad difference |
| 2026-12-30 | PR review #53 | approved | Two rounds by a separate reviewer agent. All 404 mini samples match the devkit; tests that could not tell frames apart were fixed before the merge |
| 2026-12-30 | Overlay check T2.6 (#38) | passed | `scripts/draw_boxes.py` on train samples 5, 100, 200 and 300 and val sample 20, day and night: boxes fit in all six cameras, headings are right, and parked cars also fit in the previous frame after the ego motion. Fast objects next to the car are slightly off, because cameras and lidar fire at different times. Boxes keep only the yaw, so on slopes corners can be up to 0.3 m off |
| 2026-12-30 | PR review #54 | approved | Two rounds by a separate reviewer agent. 3,307 real boxes are drawn within 1.2e-3 px of the devkit. Its missing-test finding was fixed before the merge; two small follow-ups are in T5 |
| 2026-12-30 | Build T3 (#39) | green | Six real steps on MPS from the SigLIP2-distilled checkpoint: a frozen encoder stays bit-identical (0.74 GB allocated before the optimizer step), a fine-tuned one changes (1.22 GB) |
| 2026-12-30 | PR review #55 | approved | Two rounds by a separate reviewer agent. It found missing tests for several modules at once and an unsafe resume with another `freeze`, both fixed before the merge |
| 2026-12-31 | PR review #56 | approved | Two rounds by a separate reviewer agent. It found a validation leak between image folder splits with different seeds, unchecked task heads and impossible hand-overs, all fixed before the merge; the rest is T4.1b |
| 2026-12-31 | PR review #57 | approved | Two rounds by a separate reviewer agent. It found a test that needed local data (CI was red) and a data record that was lost when resuming with other data, both fixed before the merge |
| 2026-12-31 | PR review #58 | approved | Two rounds by a separate reviewer agent. It found that a stopped stage counted as finished, that a DDP rank could keep running and that a used run folder handed over its old checkpoint, all fixed before the merge; the small rest is in the next PR |
| 2026-12-31 | PR review #60 | approved | Two rounds by a separate reviewer agent. It found that resuming could go back many epochs and that a refused start replaced the saved settings, both fixed before the merge; the two small follow-ups are in the first T5 PR |
| 2026-12-31 | PR review #62 | approved | Two rounds by a separate reviewer agent. The geometry was right in every case it tried; it found that numeric secrets under some names were no longer masked, fixed before the merge |
| 2026-12-31 | Build T5.3 (#41) | green | `ipm` with the calibration of a real mini sample at 448x800: CPU and MPS differ by at most 4e-6, 0.06 s per training step; 85% of the points are seen by one camera, 13% by two or more, 2% by none |
| 2026-12-31 | PR review #63 | approved | One round by a separate reviewer agent, which matched the lookup against its own implementation. Its findings on the contract suite are fixed in the T5.4 PR |
| 2026-12-31 | PR review #64 | approved | One round by a separate reviewer agent, which matched the attention against its own implementation. It showed that the contract suite refused a correct BEVFormer-like encoder and that half of the attention memory can be saved; both are fixed in the T5.5 PR |
| 2026-12-31 | Build T5.5 (#41) | green | `bevformer_v2` with the calibration of a real mini sample at 448x800, 50x50 cells and 3 layers: CPU and MPS differ by at most 4e-6, 0.10 s per training step; a camera sees 15-25% of the cells. After 640 steps on synthetic scenes with a one-layer head, `ipm` finds 97% and `bevformer_v2` 96% of the boxes of unseen samples to within 1.5 cells (16-19% with a mirrored or transposed map) |
| 2026-12-31 | PR review #65 | approved | One round by a separate reviewer agent on the final commit, which matched the encoder against its own implementation in both camera embedding modes. The missing tests it named are in the first T6 PR. Repeated with the camera embedding on, `bevformer_v2` still finds 96% of the synthetic boxes |
| 2026-12-31 | PR review #66 | approved | One round by a separate reviewer agent, which matched the matcher and head against the published formulas and trained them on toy scenes. The missing tests it named are in the T6.3 PR |
| 2027-01-01 | PR review #67 | approved | One round by a separate reviewer agent. The loss equals its own implementation, and two processes give the gradients of one. The missing tests it named are in the T6.4 PR; checking a detector stage before training is T6.5 |
| 2027-01-01 | Build T6.4 (#42) | green | First detector. A small `bevformer_v2` trained for 2560 steps on 512 synthetic samples (7 min on MPS) finds 85% of the boxes of unseen samples within 2 m and with the right class, at 91% precision (score above 0.3); other samples' predictions would find 3%. `experiment=bevformer_v2` runs on nuScenes-mini from the SigLIP2-distilled backbone: 60 fine-tuning steps on MPS took 2.2 s each, about 5 h for 24 epochs |
| 2027-01-01 | Settings of that synthetic run | - | `experiment=bevformer_v2 data=synthetic_multiview`, 128x256 images, batch 8, 40 epochs, `convnext_atto` from scratch, 64 channels, 24x24 cells over 48 m, 2 encoder and 3 decoder layers with 4 heads, 30 queries, both learning rates 1e-3, 50 warmup steps |
| 2027-01-01 | PR review #68 | approved | One round by a separate reviewer agent, which trained both encoders with two processes, a frozen backbone and as the second stage of a pipeline. Its small fixes are in the T6.5 PR; the learning rate for one sample per step is still to be decided |
| 2027-01-01 | PR review #69 | approved | One round by a separate reviewer agent. It found that a stage with detection and distillation was accepted but could not train, and a warning that could stop a run; both are fixed in the first T7 PR, with the tests it named |
| 2027-01-01 | First training on nuScenes-mini (#42) | done | `experiment=bevformer_v2` from the SigLIP2-distilled backbone (one epoch), frozen, `val_split=last`, 24 epochs, 55 min on MPS. On the two unseen scenes, last epoch: mAP 0.010, NDS 0.026 (car AP 0.051, pedestrian 0.051, the other classes 0). On every fourth training sample: mAP 0.553, NDS 0.464. The model memorizes the 323 training samples |
| 2027-01-01 | Build T7.1-T7.2 (#43) | green | `nuscenes_detection` equals nuscenes-devkit 1.2.0 within 1e-6 on 28 random samples, for mAP, NDS, the five errors and every AP |
| 2027-01-01 | PR review #70 | approved | One round by a separate reviewer agent, which matched the metric with the devkit on 23 further cases and with two processes. Its findings (wrong scores when the metric is called instead of updated, half precision, slow with many samples) are fixed in the T7.3 PR |
| 2027-01-01 | Samples per step (#43) | decided | The first training again, averaging 8 samples per step, with 60 warmup steps. Unseen scenes, last epoch: mAP 0.013 instead of 0.010, NDS 0.033 instead of 0.026; best epoch by loss: 0.016 and 0.031 instead of 0.013 and 0.025. The gain is small and from one run each, but it agrees with the 8 samples per step that the learning rate was made for, so it is now the default |
| 2027-01-01 | Build T7.3 (#43) | green | The scores are logged after each validation and `best.ckpt` has the highest NDS. Two CPU processes give the scores of one. Also run on MPS. The metric takes 1.3 s for 6019 samples with 300 detections each |
| 2027-01-01 | PR review #71 | approved | One round by a separate reviewer agent. The logged scores equal those it computed by hand from the checkpoint, and it repeated its 23 comparisons with the devkit. The tests and the monitor check it asked for are in the first T8 PR |
| 2027-01-01 | Build T8.1 (#44) | green | On 41 real training samples at 448x800, the cameras see 1,653 box centers and each one gets at least one feature point. Decoding the targets with an independent calculation gives the labeled centers back within 4e-5 m and the headings within 1e-6 |
| 2027-01-01 | PR review #72 | approved | One round by a separate reviewer agent, whose own calculation of the targets agrees for 3,898 boxes in cameras with pitch and roll. Its findings (centers just outside the image, where a feature cell is, a monitor check that was too strict) are fixed in the T8.2 PR |
| 2027-01-01 | Build T8.2 (#44) | green | The perspective head alone, 1280 steps on synthetic scenes: on unseen samples the median depth error is about 5% and 84% of the headings are within 30 degrees. On nuScenes-mini at 448x800, fine-tuning on MPS takes 2.42 s per step instead of 2.29 and 9.1 GB instead of 8.0. At the first step the gradient of the image encoder is 4.2 instead of 1.0 |
| 2027-01-01 | PR review #73 | approved | One round by a separate reviewer agent. The loss equals its own implementation, and it trained with two processes, mixed precision, EMA and a frozen encoder. Its findings (an unclear error when an older detector run is resumed, missing tests) are fixed in the T9 PR |
| 2027-01-01 | Build T9 (#45) | green | The fusion alone, trained on toy maps with a moving and turning car, finds the speed of objects with an error of 0.13 m/s (1.21 without history, 0.85 without the ego motion). In a small detector on synthetic scenes (512 samples, 40 epochs, 2 m cells), speed is hard to learn: with the default `velocity_weight` of 0.2 the error stays that of always predicting 0 (1.52 m/s), and with 2.0 it is 1.30 instead of 1.51. On nuScenes-mini at 448x800, fine-tuning on MPS takes 2.67 s per step instead of 2.40, with the same 9.1 GB |
| 2027-01-01 | Longer speed test (#45) | done | The small detector of T9 with `velocity_weight=2.0`, 120 instead of 40 epochs: the speed error on unseen synthetic samples is 0.84 m/s, against 1.49 for always predicting 0 |
| 2027-01-01 | PR review #74 | approved | One round by a separate reviewer agent. The warp equals its own implementation, and the gradients equal those of a reference that computes the earlier maps apart. Its findings (resuming with another earlier frame, dropout in the earlier frames) are fixed in the T10 PR |
| 2027-01-01 | Build T10 (#46) | green | `cli.eval` on the detector trained on nuScenes-mini, with the official split: nuscenes-devkit 1.2.0 reads the results file and gives mAP 0.0675 and NDS 0.0674; ours are 0.0675 and 0.0673. The difference is the rule that leaves out bicycles in bike racks (without it, the devkit gives NDS 0.0673), and the tilt of the car. These scores are too good, because the detector was trained on those scenes; the run says so |

## Decisions
- 2026-12-31: `bevformer_v2` has a camera embedding, on by default as in the reference (requested by @claudiu-decean). It fixes the number and order of the cameras; `camera_embedding=false` lifts that.
- 2026-12-31: While building the detector, stages start from the existing SigLIP2 checkpoint (requested by @claudiu-decean). It was trained with `val_split=last`, so the detector uses that split too, and its scores are not comparable with the official one. The full pipeline (T11) distills from DINOv3 and SigLIP2 on the official split.
- 2026-12-30: Every PR needs a review by a separate agent before it merges (requested by @claudiu-decean; software_factory #17).
- 2026-12-30: The image encoder contract fixes the strides at 4, 8, 16 and 32. `timm_image` now takes the last four stages of a backbone: `resnet18` also has a stride-2 stage, so the fixed indices 0–3 would have fed the neck the wrong maps without an error. ConvNeXt is unaffected.
- 2026-12-30: BEVFormer v2, not v1 (requested by @claudiu-decean).
- 2026-12-30: The spec, design, test plan and tasks were drafted together, because `/plan` was requested before a spec existed. Both were approved before any issue, branch or code.

## Open questions / risks
- See the risks in design.md.

## Follow-ups (out of scope)
- Two-stage object queries from the paper (skipped by @claudiu-decean for now), Group DETR, future frames, image- and BEV-space augmentation, detector export.
- A full nuScenes run on a cloud GPU.
