.PHONY: help setup data features splits experiments tables test lint format clean

PY ?= uv run python
MAB ?= uv run mab

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-14s %s\n", $$1, $$2}'

setup: ## Create the Python 3.11 environment and install the project
	uv python install 3.11
	uv sync --extra features --extra dev

data: ## Download RAVDESS and CREMA-D into data/ (see data/README.md)
	$(PY) scripts/download_data.py --dataset all

splits: ## Build the actor-independent RAVDESS folds
	$(MAB) splits --config configs/ravdess.yaml

features: ## Extract and cache face, eye and voice features (Parquet)
	$(MAB) features --config configs/ravdess.yaml
	$(MAB) features --config configs/cremad.yaml

experiments: ## Run the implemented experiments (E1 to E3, E5)
	$(MAB) run --config configs/experiments/e1_unimodal.yaml
	$(MAB) run --config configs/experiments/e2_fusion.yaml
	$(MAB) run --config configs/experiments/e3_cross_dataset.yaml
	$(MAB) run --config configs/experiments/e5_human_agreement.yaml

tables: ## Rebuild the tables in README.md from results/runs/
	$(PY) scripts/make_tables.py

test: ## Run the unit tests
	uv run pytest

lint: ## Lint and check formatting
	uv run ruff check .
	uv run ruff format --check .

format: ## Apply formatting and auto-fixes
	uv run ruff format .
	uv run ruff check --fix .

clean: ## Remove caches and generated artefacts (keeps data/ and results/runs/)
	rm -rf .pytest_cache .ruff_cache **/__pycache__ build dist
