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
- Torch build: `make setup TORCH=cpu` (default; on macOS this is the PyPI wheel with MPS) or `TORCH=cu128` on Linux with CUDA.
- Tests: `-m integration` crosses boundaries. `network` and `slow` are deselected by default. `mps` needs an Apple GPU.

## Conventions
- Conventional Commits (`feat:`, `fix:`, `chore:` ...). PR titles too (CI-enforced).
- Branch per change: `feat/<id>-<slug>`, `fix/<id>-<slug>`. Never push to `main`.
- TDD: write a failing test first; bug fixes need a regression test.
- Keep PRs small (< ~400 changed lines).

## Boundaries
- Never commit secrets or `.env` files; gitleaks runs in pre-commit and CI.
- Ask before: adding dependencies, changing public APIs, DB migrations,
  editing `.github/workflows/`, deleting files.
- Do not disable lint rules, type checks, or tests to make CI pass.

## Software factory
Use the `factory-workflow` skill for non-trivial work. Specs: `docs/specs/<id>/`.
