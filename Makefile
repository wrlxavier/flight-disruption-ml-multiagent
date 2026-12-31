.PHONY: help install data manifest verify-data audit sanitize-vra ingest-auxiliary report-splits features lag-sensitivity rolling-origin train calibrate benchmark-treeshap register-champion rollback-champion evaluate-thresholds evaluate-holdout drift lint format format-check typecheck test test-integration check

.DEFAULT_GOAL := help

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-18s %s\n", $$1, $$2}'

install: ## Install Python dependencies via uv
	uv sync

data: ## Acquire missing raw source data idempotently (skips existing files)
	uv run python -m flight_ml.infrastructure.data.cli acquire

manifest: ## Generate or update data/manifest.json from consumed raw inputs
	uv run python -m flight_ml.infrastructure.data.cli manifest

verify-data: ## Verify all consumed source files against data/manifest.json
	uv run python -m flight_ml.infrastructure.data.cli verify

audit: ## Run empirical raw-data audit directly over data/raw/
	uv run python -m flight_ml.infrastructure.data.cli audit

sanitize-vra: ## Sanitize raw ANAC VRA CSVs with Polars into data/interim/
	uv run python -m flight_ml.infrastructure.data.cli sanitize-vra

ingest-auxiliary: ## Ingest METAR, aerodromes, and holidays into data/interim/
	uv run python -m flight_ml.infrastructure.data.cli ingest-auxiliary

report-splits: ## Verify temporal splits, 48h purges, and report split counts
	uv run python -m flight_ml.infrastructure.data.cli report-splits

features: ## Build causal T-2 h feature matrices into data/processed/ (zero 2026 holdout rows)
	uv run python -m flight_ml.infrastructure.features.cli build

lag-sensitivity: ## Measure 2025 performance sensitivity to 27-day ANAC VRA publication lag
	uv run python -m flight_ml.infrastructure.evaluation.cli lag-sensitivity --write-json

rolling-origin: ## Run 12-fold 2025 CPU LightGBM rolling-origin harness and log to MLflow 3 SQLite
	uv run python -m flight_ml.infrastructure.evaluation.cli rolling-origin --experiment m1-08-harness-verification --tag run_purpose=harness_verification

train: ## Re-run the 2025 ablation ladder (Steps 0-3) and target comparison into MLflow 3 SQLite
	uv run python -m flight_ml.infrastructure.evaluation.cli train

calibrate: ## Run 2025 walk-forward probability calibration (Raw vs. Platt vs. Isotonic) into MLflow 3 SQLite
	uv run python -m flight_ml.infrastructure.evaluation.cli calibrate

benchmark-treeshap: ## Run 1-thread CPU TreeSHAP latency & additivity benchmark (0 holdout rows)
	uv run python -m flight_ml.infrastructure.evaluation.cli benchmark-treeshap

register-champion: ## Train 2023-2024 booster + 2025 FrozenEstimator calibrator, gate-check & register @champion
	uv run python -m flight_ml.infrastructure.evaluation.cli register-champion

rollback-champion: ## Reassign @champion to the previous registered version (aliases only)
	uv run python -m flight_ml.infrastructure.evaluation.cli rollback-champion

evaluate-thresholds: ## Evaluate criticality decision thresholds & sensitivity on 2025 OOF only
	uv run python -m flight_ml.infrastructure.evaluation.cli thresholds

evaluate-holdout: ## Run one-shot blind Jan-Oct/2026 holdout evaluation on frozen @champion
	uv run python -m flight_ml.infrastructure.evaluation.cli evaluate-holdout --confirm-final-evaluation

drift: ## Compute 2024-2025 PSI, KS, prior shift, 27d lag reconciliation & regime-shift report
	uv run python -m flight_ml.infrastructure.evaluation.cli drift

lint: ## Run Ruff linter
	uv run ruff check src tests

format: ## Format code with Ruff
	uv run ruff format src tests

format-check: ## Check formatting without modifying files
	uv run ruff format --check src tests

typecheck: ## Run mypy in strict mode
	uv run mypy src tests

test: ## Run unit, architecture, and leakage tests (outbound network blocked)
	uv run pytest -m "unit or architecture or leakage"

test-integration: ## Run integration tests
	uv run pytest -m "integration"

check: lint format-check typecheck test ## Run full quality gate
