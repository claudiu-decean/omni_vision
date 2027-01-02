.DEFAULT_GOAL := help
.PHONY: help setup lint format typecheck test build audit run train train-poc train-pipeline cache-teachers eval export benchmark clean

help: ## Show targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*## "}{printf "  %-15s %s\n",$$1,$$2}'

TORCH ?= cpu
# Always pass the torch extra: a bare `uv run` re-syncs without extras and swaps torch
# for PyPI's default (CUDA) build on Linux.
EXTRAS := --extra $(TORCH) --extra export
RUN := uv run $(EXTRAS)
WORKERS ?= 4

setup: ## Install dependencies (incl. dev); TORCH=cpu|cu132 selects the torch build on Linux
	uv sync $(EXTRAS) --dev

lint: ## Lint + format check (ruff incl. bandit-style S rules)
	$(RUN) ruff check .
	$(RUN) ruff format --check .

format: ## Auto-format and fix
	$(RUN) ruff format .
	$(RUN) ruff check --fix .

typecheck: ## Static type checking
	$(RUN) mypy src tests scripts

test: ## Run tests with coverage in WORKERS=4 processes (asserts the selected torch build first)
	$(RUN) python scripts/check_torch.py $(TORCH)
	OMP_NUM_THREADS=1 $(RUN) pytest -n $(WORKERS) --dist=worksteal

build: ## Build sdist + wheel, and check the wheel ships the config tree
	rm -rf dist
	uv build
	$(RUN) python scripts/check_wheel.py dist

# CVE-2026-137940: Pillow ImageMath divide/modulo crash, no fix released; omni-vision never uses
# PIL.ImageMath (not reachable). Remove when fixed: https://github.com/claudiu-decean/omni_vision/issues/13
AUDIT_IGNORE := --ignore-vuln CVE-2026-137940

audit: ## Vulnerability audit of dependencies
	$(RUN) pip-audit --skip-editable $(AUDIT_IGNORE)

run: ## Run the app
	$(RUN) python -m omni_vision

# torch reads PYTORCH_ENABLE_MPS_FALLBACK once at import, so it is exported here, not set from config.
train: ## Train; pass Hydra overrides via ARGS, e.g. make train ARGS="experiment=poc_distill"
	PYTORCH_ENABLE_MPS_FALLBACK=1 $(RUN) python -m omni_vision.cli.train $(ARGS)

train-poc: ## Run the PoC experiment (nuScenes-mini, both teachers); add overrides via ARGS
	$(MAKE) train ARGS="experiment=poc_distill $(ARGS)"

train-pipeline: ## Train several stages, e.g. make train-pipeline ARGS="pipeline=tiny"
	PYTORCH_ENABLE_MPS_FALLBACK=1 $(RUN) python -m omni_vision.cli.pipeline $(ARGS)

cache-teachers: ## Precompute teacher features, e.g. ARGS="experiment=poc_distill teacher_provider.cache_dir=cache/mini"
	PYTORCH_ENABLE_MPS_FALLBACK=1 $(RUN) python -m omni_vision.cli.cache_teachers $(ARGS)

eval: ## Compare a checkpoint with its teachers, or a detector with the labels, e.g. make eval ARGS="ckpt=path/to/best.ckpt"
	PYTORCH_ENABLE_MPS_FALLBACK=1 $(RUN) python -m omni_vision.cli.eval $(ARGS)

export: ## Export a checkpoint, e.g. make export ARGS="ckpt=path/to/last.ckpt format=onnx"
	$(RUN) python -m omni_vision.cli.export $(ARGS)

benchmark: ## Benchmark exported runtimes on CPU, e.g. make benchmark ARGS="ckpt=path/to/best.ckpt"
	$(RUN) python -m omni_vision.cli.benchmark $(ARGS)

clean:
	rm -rf dist .pytest_cache .mypy_cache .ruff_cache coverage .coverage
