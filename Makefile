.DEFAULT_GOAL := help
.PHONY: help setup lint format typecheck test build audit run clean

help: ## Show targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*## "}{printf "  %-10s %s\n",$$1,$$2}'

TORCH ?= cpu

setup: ## Install dependencies (incl. dev); TORCH=cpu|cu128 selects the torch build on Linux
	uv sync --extra $(TORCH) --dev

lint: ## Lint + format check (ruff incl. bandit-style S rules)
	uv run ruff check .
	uv run ruff format --check .

format: ## Auto-format and fix
	uv run ruff format .
	uv run ruff check --fix .

typecheck: ## Static type checking
	uv run mypy src tests

test: ## Run tests with coverage
	uv run pytest

build: ## Build sdist + wheel
	uv build

# CVE-2026-137940: Pillow ImageMath divide/modulo crash, no fix released; omni-vision never uses
# PIL.ImageMath (not reachable). Remove when fixed: https://github.com/claudiu-decean/omni_vision/issues/13
AUDIT_IGNORE := --ignore-vuln CVE-2026-137940

audit: ## Vulnerability audit of dependencies
	uv run pip-audit --skip-editable $(AUDIT_IGNORE)

run: ## Run the app
	uv run python -m omni_vision

clean:
	rm -rf dist .pytest_cache .mypy_cache .ruff_cache coverage .coverage
