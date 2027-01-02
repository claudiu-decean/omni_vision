# AGENTS.md

> Instructions for AI coding agents (Claude Code, Codex, Copilot, Gemini, ...).

## Project
omni-vision: Configurable multi-modal, multi-task vision module (PyTorch Lightning + Hydra) with DINOv3/SigLIP2 distillation
Stack: python. See `docs/adr/` for key decisions.

## Commands (run from repo root)
| Task | Command |
|---|---|
| Setup | `make setup` |
| Lint | `make lint` |
| Format | `make format` |
| Typecheck | `make typecheck` |
| Test | `make test` |
| Build | `make build` |
| Security audit | `make audit` |

Before every commit: `make lint typecheck test` must pass.
CI runs the same targets (`.github/workflows/ci.yml`).

## Architecture (see docs/specs/2-omni-vision-poc/design.md)
- `src/omni_vision/core/`: `registry.py` (components are built by `name:`, never by Hydra `_target_`), `types.py` (Batch, Features, outputs), `errors.py`.
- `configs/`: Hydra tree. Groups are `model`, `teachers`, `tasks`, `data`, `trainer`, `logger`, `optim` and `experiment`. Compose it in code with `omni_vision.config.compose([...])`.
- Teachers and tasks are dicts keyed by name: `teachers@teachers.<name>`, `tasks@tasks.<name>`. Remove one with `~tasks.<name>`.
- Torch build: `make setup TORCH=cpu` (the default; on macOS this is the PyPI wheel with MPS), or `TORCH=cu132` on Linux with CUDA. Both pin the same torch minor.
- Tracking: `logger=mlflow` (default), `wandb` (extra) or `none`. Send a config to a tracker or checkpoint only through `utils.redact.redact`.
- Checkpoints: `<run dir>/checkpoints/{best,last}.ckpt`; resume with `ckpt_path=<path>`. `init.ckpt=<path>` starts a new run from the modules in `init.modules`; `freeze=[encoders.image]` keeps modules fixed.
- Detector: `experiment=bevformer_v2`; `experiment=bevformer_v2_base` is the large one for cloud GPUs (`model.bev_encoder.recompute_layers` saves its memory). New components: `docs/add-a-component.md`. Swap the BEV encoder with `model/bev_encoder=<name>` (options in `configs/model/bev_encoder/`). `num_cameras` (only `bevformer_v2` has it) must equal the number of `data.cameras`. `data.history` lists the earlier keyframes to fuse (`[-1]` by default); `data.history=[]` uses one frame. `tasks.perspective` is an extra loss that trains the backbone directly; remove it with `~tasks.perspective`, for example with a frozen backbone.
- Teacher cache: `make cache-teachers ARGS="<training overrides> teacher_provider.cache_dir=cache/<name>"`, then train with `teacher_provider.mode=offline data.augment=false`. If you change the un-augmented transform's pixels, change `EVAL_TRANSFORM` too.
- Eval: `make eval ARGS="ckpt=<path>"` (config `configs/eval.yaml`, prompts in `configs/eval/`). Read `teacher_labels` in `eval.json` before trusting a zero-shot agreement score. For a detector it writes the nuScenes scores, `results_<task>.json` in the official format and `bev/*.png` (labels black, detections colored) instead. Detectors export too; in CoreML, in fp32 only, and with `history_valid` as int32 0 or 1.
- Pipeline: `make train-pipeline ARGS="pipeline=<name>"` runs the stages of `configs/pipeline/<name>.yaml` in order, each a `cli.train` process in `<run dir>/<stage>`. `pipeline/plan.py` checks everything before the first stage starts; add new checks there. `resume=<run dir>` skips finished stages; the state is in `<run dir>/pipeline.json` (`pipeline/state.py`).
- Full detector pipeline: `make train-pipeline ARGS="pipeline=bevformer_v2"` distills the backbone and trains BEVFormer v2, both with `data.val_split=official`. `stages.detector.freeze=[encoders.image]` freezes the backbone.
- PoC: `make train-poc` runs `experiment=poc_distill`. NVIDIA machines: `scripts/cloud_gpu_run.sh` and `docs/runbooks/cloud-gpu.md`.
- Export: `make export ARGS="ckpt=<path> format=onnx|coreml"` (config `configs/export.yaml`; CoreML needs macOS). Load a trained student with `training.checkpoint.load_student`; it never builds a teacher.
- Benchmark: `make benchmark ARGS="ckpt=<path> [runtimes=[onnx,coreml,pytorch]]"` (config `configs/benchmark.yaml`; CPU only, reuses `onnx_path`/`coreml_path` if given, writes `benchmark.json`).
- **Always run through make, or `uv run --extra <variant> ...`.** A bare `uv run` re-syncs without the extra and swaps torch for PyPI's default CUDA build on Linux. `make test` asserts the build first (`scripts/check_torch.py`). Use `UV_NO_SYNC=1 uv run ...` after `make setup` if you prefer.
- Config checks Hydra can't express live in `omni_vision.config.validate()`. Only teachers referenced by a task are loaded (`active_teachers`).
- Tests: `make test` runs 4 processes (`WORKERS=0` for one, for example to debug). `-m integration` crosses boundaries. `network` and `slow` are deselected by default. `mps` needs an Apple GPU.

## Conventions
- Conventional Commits (`feat:`, `fix:`, `chore:` ...). PR titles too (CI-enforced).
- Branch per change: `feat/<id>-<slug>`, `fix/<id>-<slug>`. Never push to `main`.
- TDD: write a failing test first; bug fixes need a regression test.
- Keep PRs small (< ~400 changed lines).

## Stack skills
`.claude/skills/stack-*` and `.agents/skills/stack-*` are generic copies from `software_factory`. Do not edit them here; refresh them with `stack_tailor.py apply`. Where they differ from this file, this file wins:
- Run through make or `uv run --extra <variant> ...`, never a bare `uv run`.
- Integration tests: `-m "integration and not network and not slow"`. A plain `-m integration` also selects tests that download real models.
- There is no `gpu` marker. Use `mps`, or register a new marker in `pyproject.toml` first.
- Warnings are errors in tests, so `use_deterministic_algorithms(True, warn_only=True)` can fail a test.
- Ask before adding a dependency the skills suggest (`hypothesis`, `testcontainers`). The torch version cap is deliberate.

## Boundaries
- Never commit secrets or `.env` files; gitleaks runs in pre-commit and CI.
- Ask before: adding dependencies, changing public APIs, DB migrations,
  editing `.github/workflows/`, deleting files.
- Do not disable lint rules, type checks, or tests to make CI pass.

## Software factory
Use the `factory-workflow` skill for non-trivial work. Specs: `docs/specs/<id>/`.
