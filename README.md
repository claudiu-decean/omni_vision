# omni-vision

Configurable multi-modal, multi-task vision module (PyTorch Lightning + Hydra) with DINOv3/SigLIP2 distillation

[![CI](https://github.com/claudiu-decean/omni-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/claudiu-decean/omni-vision/actions/workflows/ci.yml)
[![CodeQL](https://github.com/claudiu-decean/omni-vision/actions/workflows/codeql.yml/badge.svg)](https://github.com/claudiu-decean/omni-vision/actions/workflows/codeql.yml)

## Quickstart
```bash
make setup     # install toolchain deps
make test      # run tests
make build     # build artifacts
```

## Development
| Task | Command |
|---|---|
| Lint | `make lint` |
| Format | `make format` |
| Typecheck | `make typecheck` |
| Test | `make test` |
| Security audit | `make audit` |

Install git hooks once: `pre-commit install`.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow and [AGENTS.md](AGENTS.md)
for AI-agent instructions.

## Project docs
- Specs: [docs/specs/](docs/specs/)
- Architecture decisions: [docs/adr/](docs/adr/)
- Runbooks: [docs/runbooks/](docs/runbooks/)

## License
Apache-2.0. See [LICENSE](LICENSE).
