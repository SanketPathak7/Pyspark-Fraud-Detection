.DEFAULT_GOAL := help

PYTHON        := python3
DOCKER_TAG    := fraud-pipeline:latest
COMPOSE       := docker compose -f docker/docker-compose.yml

# ── Help ──────────────────────────────────────────────────────────────────────
.PHONY: help
help:
	@echo ""
	@echo "  fraud-detection-spark – available commands"
	@echo "  ─────────────────────────────────────────────"
	@echo "  make setup          Install Python dependencies"
	@echo "  make sample-data    Generate synthetic IEEE-CIS-shaped data (50 K rows)"
	@echo "  make sample-data-full  Generate 590 K rows (full scale)"
	@echo "  make pipeline       Run full ETL → features → train → evaluate"
	@echo "  make test           Run unit tests"
	@echo "  make docker-build   Build Docker image"
	@echo "  make docker-run     Run pipeline inside Docker"
	@echo "  make mlflow-ui      Start MLflow UI at http://localhost:5000"
	@echo "  make clean          Remove generated data and artefacts"
	@echo ""

# ── Setup ─────────────────────────────────────────────────────────────────────
.PHONY: setup
setup:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

# ── Data generation ───────────────────────────────────────────────────────────
.PHONY: sample-data
sample-data:
	$(PYTHON) scripts/generate_sample.py --rows 50000 --fraud-rate 0.035

.PHONY: sample-data-full
sample-data-full:
	$(PYTHON) scripts/generate_sample.py --rows 590540 --fraud-rate 0.035

# ── Pipeline stages ───────────────────────────────────────────────────────────
.PHONY: pipeline
pipeline:
	$(PYTHON) jobs/run_pipeline.py

.PHONY: pipeline-spark-xgb
pipeline-spark-xgb:
	$(PYTHON) jobs/run_pipeline.py --use-spark-xgb --num-workers 2

.PHONY: pipeline-skip-ingest
pipeline-skip-ingest:
	$(PYTHON) jobs/run_pipeline.py --skip-ingest

# ── Tests ─────────────────────────────────────────────────────────────────────
.PHONY: test
test:
	$(PYTHON) -m pytest tests/ -v --tb=short

.PHONY: test-etl
test-etl:
	$(PYTHON) -m pytest tests/test_etl.py -v

.PHONY: test-features
test-features:
	$(PYTHON) -m pytest tests/test_features.py -v

# ── Docker ────────────────────────────────────────────────────────────────────
.PHONY: docker-build
docker-build:
	docker build -f docker/Dockerfile -t $(DOCKER_TAG) .

.PHONY: docker-run
docker-run:
	$(COMPOSE) run --rm pipeline

.PHONY: docker-sample-data
docker-sample-data:
	$(COMPOSE) run --rm pipeline python scripts/generate_sample.py --rows 50000

# ── MLflow ────────────────────────────────────────────────────────────────────
.PHONY: mlflow-ui
mlflow-ui:
	$(PYTHON) -m mlflow ui --host 0.0.0.0 --port 5000 --backend-store-uri mlruns

# ── Clean ─────────────────────────────────────────────────────────────────────
.PHONY: clean
clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	rm -rf spark-warehouse derby.log metastore_db
	@echo "Cleaned Python cache and Spark metastore."

.PHONY: clean-data
clean-data: clean
	rm -rf data/processed data/features data/models mlruns reports/figures
	@echo "Cleaned all pipeline outputs."
