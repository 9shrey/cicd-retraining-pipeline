# Makefile — one-liners for every workflow.
# Requires: uv (https://docs.astral.sh/uv/), docker, docker compose.

PYTHON ?= python3.11
UV     ?= uv
COMPOSE := docker compose -f infra/docker-compose.yml

.DEFAULT_GOAL := help
.PHONY: help bootstrap install lock fmt lint typecheck test cov \
        up down logs clean \
        demo-drift demo-retrain demo-deploy demo-rollback \
        drift train evaluate promote deploy

help: ## Show this help
	@awk 'BEGIN {FS = ":.*##"; printf "\nTargets:\n"} /^[a-zA-Z_-]+:.*##/ { printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2 }' $(MAKEFILE_LIST)

# ---------- environment ----------

install: ## Create venv and install dev dependencies
	$(UV) sync --extra dev

lock: ## Refresh uv.lock
	$(UV) lock

bootstrap: install up ## Full local bootstrap: deps + infra + seed data
	$(UV) run python -m src.data.seed_reference || true
	@echo "✅ Bootstrap complete. MLflow: http://localhost:5000  Grafana: http://localhost:3000"

# ---------- code quality ----------

fmt: ## Format code
	$(UV) run ruff format src tests
	$(UV) run ruff check --fix src tests

lint: ## Lint code
	$(UV) run ruff check src tests
	$(UV) run ruff format --check src tests

typecheck: ## Static type-check src/
	$(UV) run mypy

test: ## Run unit tests
	$(UV) run pytest

cov: ## Run tests with coverage report
	$(UV) run pytest --cov-report=html

# ---------- infrastructure ----------

up: ## Start local stack (mlflow, minio, prometheus, grafana)
	$(COMPOSE) up -d

down: ## Stop local stack
	$(COMPOSE) down

logs: ## Tail infra logs
	$(COMPOSE) logs -f

clean: ## Remove caches and build artifacts
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov dist build *.egg-info

# ---------- pipeline stages ----------

drift: ## Run drift detection on data/incoming/
	$(UV) run python -m src.drift.runner

train: ## Run trainer (local backend)
	$(UV) run python -m src.training.trainer --backend local

evaluate: ## Run evaluation gates on staging model
	$(UV) run python -m src.evaluation.gates

promote: ## Run champion–challenger promotion logic
	$(UV) run python -m src.promotion.champion_challenger

deploy: ## Orchestrate shadow → canary → blue-green
	$(UV) run python -m src.deployment.rollout

# ---------- demos (acceptance criteria) ----------

demo-drift: ## Inject drifted batch and run drift workflow
	$(UV) run python -m src.demos.inject_drift
	$(MAKE) drift

demo-retrain: ## Full local pipeline: drift → train → evaluate → promote
	$(MAKE) drift && $(MAKE) train && $(MAKE) evaluate && $(MAKE) promote

demo-deploy: ## Demonstrate shadow + canary + blue-green
	$(MAKE) deploy

demo-rollback: ## Force SLO breach and observe automatic rollback
	$(UV) run python -m src.demos.force_rollback
