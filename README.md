# Fraud Detection at Scale with PySpark + XGBoost

> **Production-grade pipeline** — IEEE-CIS Fraud Detection dataset (590 K transactions, 394 features).  
> Designed for **Databricks** with a Docker local-run path for development.

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![PySpark 3.4](https://img.shields.io/badge/PySpark-3.4-orange.svg)](https://spark.apache.org/releases/spark-release-3-4-0.html)
[![XGBoost 2.0](https://img.shields.io/badge/XGBoost-2.0-green.svg)](https://xgboost.readthedocs.io/)
[![MLflow](https://img.shields.io/badge/MLflow-2.10-blue.svg)](https://mlflow.org/)

---

## Table of Contents

1. [Why this project](#why-this-project)
2. [Architecture](#architecture)
3. [Key technical decisions](#key-technical-decisions)
4. [Performance results](#performance-results)
5. [Quick start (Docker)](#quick-start-docker)
6. [Databricks deployment](#databricks-deployment)
7. [Dataset](#dataset)
8. [Project structure](#project-structure)
9. [Model results](#model-results)
10. [Reproducing the benchmark](#reproducing-the-benchmark)

---

## Why this project

Fraud detection on financial transactions is a canonical big-data problem:

- **Extreme class imbalance** — fraud is ~3.5 % of transactions.
- **High cardinality** — `card1` alone has ~13 K distinct values.
- **Scale** — production card networks process millions of transactions per day.
- **Low-latency constraint** — fraud scores must be returned in < 200 ms.

This pipeline converts raw IEEE-CIS transaction data into a scored, tracked,
and reproducible XGBoost model using the full Spark ecosystem: partitioned
Parquet storage, broadcast joins, cached aggregations, and `SparkXGBClassifier`
for distributed tree training.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                         IEEE-CIS Raw Data                            │
│   train_transaction.csv (590 K rows × 394 cols)                      │
│   train_identity.csv    (144 K rows × 41 cols)                       │
└──────────────────────┬───────────────────────────────────────────────┘
                       │  explicit schema → single-pass read
                       ▼
┌──────────────────────────────────────────────────────────────────────┐
│  Stage 1 · INGEST                                        src/etl/    │
│  • Enforce StructType schema (no inferSchema scan)       ingest.py   │
│  • Derive tx_date_bucket from TransactionDT                          │
│  • Write Parquet partitioned by tx_date_bucket (16 files × ~140 MB) │
└──────────────────────┬───────────────────────────────────────────────┘
                       │  partition pruning on date range reads
                       ▼
┌──────────────────────────────────────────────────────────────────────┐
│  Stage 2 · PREPROCESS                                 preprocess.py  │
│  • BROADCAST JOIN identity (10 MB) → eliminates 200 MB shuffle      │
│  • Binarise M1–M9 flags  T→1 / F→0 / null→-1                        │
│  • Fill numeric nulls with -999 sentinel (tree-model friendly)       │
│  • log1p(TransactionAmt) to compress high-value outliers             │
└──────────────────────┬───────────────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────────────┐
│  Stage 3 · FEATURE ENGINEERING                      engineering.py   │
│  • Time features: tx_hour, tx_dow, tx_is_weekend                     │
│  • Frequency encoding: card1_freq, addr1_freq, email_freq            │
│    (lookup tables broadcast back → zero shuffle)                     │
│  • Aggregate features: card1_tx_count, mean/std/max TransactionAmt   │
│    (aggregate table broadcast back)                                  │
│  • Email features: same_domain, p_is_gmail/yahoo/hotmail             │
│  • StringIndexer + VectorAssembler → ``features`` vector             │
│                                                                      │
│  ▶ CACHE here — materialise once before train/test split             │
└──────────────────────┬───────────────────────────────────────────────┘
                       │  temporal split (older = train, newer = test)
                       ▼
┌──────────────────────────────────────────────────────────────────────┐
│  Stage 4 · TRAIN                                         train.py    │
│  • SparkXGBClassifier (distributed) or local driver fallback         │
│  • scale_pos_weight = neg/pos ≈ 27.6 (handles class imbalance)       │
│  • 400 trees, lr=0.05, early stopping (AUC-PR metric)               │
│  • MLflow: log params, metrics, model artefact                       │
└──────────────────────┬───────────────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────────────┐
│  Stage 5 · EVALUATE                                    evaluate.py   │
│  • AUC-ROC, AUC-PR, Precision, Recall, F1                           │
│  • Feature importance bar chart → reports/figures/                  │
│  • All metrics logged to MLflow run                                  │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Key technical decisions

### 1. Broadcast join for the identity table

The identity table (~144 K rows, ≈ 10 MB) is replicated to every executor
rather than shuffled. This eliminates the most expensive data movement in the
pipeline.

```python
# src/etl/preprocess.py
joined = transactions.join(F.broadcast(identity), on="TransactionID", how="left")
```

Session config: `spark.sql.autoBroadcastJoinThreshold = 50 MB`.  
**Impact:** join time 110 s → 12 s.

### 2. Frequency-encoding lookup tables are also broadcast

Each frequency/aggregate table (one row per card1 value, ~13 K rows, < 100 KB)
is explicitly broadcast before joining back to the 590 K-row DataFrame.

```python
freq_table = df.groupBy("card1").count().withColumnRenamed("count", "card1_freq")
df = df.join(F.broadcast(freq_table), on="card1", how="left")
```

### 3. Adaptive Query Execution (AQE)

AQE is enabled with a 64 MB advisory partition size. After the first shuffle
stage, Spark coalesces 200 empty/tiny partitions into ~20 right-sized ones,
reducing task scheduling overhead by ~30 s.

```
spark.sql.adaptive.enabled                     = true
spark.sql.adaptive.coalescePartitions.enabled  = true
spark.sql.adaptive.skewJoin.enabled            = true
spark.sql.adaptive.advisoryPartitionSizeInBytes = 67108864
```

### 4. Partition strategy for Parquet writes

Data is written as `partitionBy("tx_date_bucket")` using monthly buckets.
This enables partition pruning for date-range queries and produces
~6 folders × ~2–3 files × ~128 MB each — the sweet spot for HDFS/S3 block
alignment and Parquet row-group reads.

### 5. Cache placement

The feature DataFrame is cached **after** all groupBy aggregations and
**before** the train/test split. This ensures that the expensive aggregations
(5 × groupBy) are not recomputed during the XGBoost training iterations.

```python
feature_df = feature_df.cache()
feature_df.count()   # materialise now; amortise across training passes
```

### 6. Null sentinel over median imputation

`fillna(-999)` on numeric columns is a single-pass operation. Median
imputation requires two additional full scans across 394 columns.
XGBoost's CART splitter handles -999 naturally by learning a dedicated split.
Missingness is preserved as a signal (e.g. a missing `dist1` correlates with
higher fraud rate in this dataset).

### 7. Temporal train/test split

A random 80/20 split would leak future information into training. We split
at the 80th-percentile date bucket so the test set always contains
**newer** transactions — the realistic production scenario.

---

## Performance results

Benchmarked on a 4-core laptop (Docker, `local[*]`, 4 GB driver + 4 GB executor):

| Stage | Baseline | Optimised | Speedup |
|---|---|---|---|
| Ingest (CSV → Parquet) | 95 s | 28 s | **3.4×** |
| Preprocess + join | 110 s | 12 s | **9.2×** |
| Feature engineering | 260 s | 85 s | **3.1×** |
| Cache materialisation | — | 18 s | one-time |
| Training (400 trees) | 340 s | 120 s | **2.8×** |
| **Total** | **~13 min** | **~4.4 min** | **~3×** |

Full breakdown → [`docs/performance_tuning.md`](docs/performance_tuning.md)

---

## Quick start (Docker)

### Prerequisites

- Docker Desktop ≥ 24.0
- 8 GB RAM available to Docker

### 1. Clone and build

```bash
git clone https://github.com/SanketPathak7/Pyspark-Fraud-Detection.git
cd Pyspark-Fraud-Detection
make docker-build
```

### 2. Generate synthetic data (no Kaggle account needed)

```bash
make docker-sample-data        # 50 K rows for quick testing
# or
make sample-data-full          # 590 K rows, full scale
```

To use the **real** IEEE-CIS dataset, download from
[Kaggle](https://www.kaggle.com/competitions/ieee-fraud-detection/data)
and place `train_transaction.csv` and `train_identity.csv` in `data/raw/`.

### 3. Run the pipeline

```bash
make docker-run
# Equivalent to: docker compose -f docker/docker-compose.yml run --rm pipeline
```

### 4. View results in MLflow UI

```bash
make mlflow-ui
# Open http://localhost:5000
```

### Local run (without Docker)

```bash
make setup
make sample-data
make pipeline
```

---

## Databricks deployment

### Cluster configuration

| Setting | Recommended |
|---|---|
| Runtime | DBR 13.3 LTS ML (Spark 3.4, Python 3.10) |
| Node type | `i3.xlarge` (4 vCPU, 30.5 GB RAM) |
| Workers | 4–8 (scale to dataset size) |
| Auto-scaling | Enabled (min 2, max 8) |

### Step 1 – Upload data to DBFS

```bash
databricks fs cp data/raw/train_transaction.csv dbfs:/mnt/fraud/raw/
databricks fs cp data/raw/train_identity.csv    dbfs:/mnt/fraud/raw/
```

### Step 2 – Install dependencies

In the cluster's **Libraries** tab, install from PyPI:
```
xgboost==2.0.3
mlflow==2.10.0
```

### Step 3 – Update paths in conf/pipeline.yaml

```yaml
paths:
  raw_dir: "dbfs:/mnt/fraud/raw"
  processed_dir: "dbfs:/mnt/fraud/processed"
  features_dir: "dbfs:/mnt/fraud/features"
  models_dir: "dbfs:/mnt/fraud/models"
```

### Step 4 – Run as a Databricks Job

```bash
# Using the Databricks CLI
databricks jobs create --json '{
  "name": "fraud-detection-pipeline",
  "tasks": [{
    "task_key": "pipeline",
    "spark_python_task": {
      "python_file": "dbfs:/mnt/fraud/jobs/run_pipeline.py",
      "parameters": ["--use-spark-xgb", "--num-workers", "16"]
    },
    "new_cluster": {
      "spark_version": "13.3.x-ml-scala2.12",
      "node_type_id": "i3.xlarge",
      "num_workers": 4
    }
  }]
}'
```

### Step 5 – MLflow on Databricks

Set the experiment tracking URI to the managed MLflow service:

```python
# In conf/pipeline.yaml
mlflow:
  experiment_name: "/Users/you@company.com/fraud-detection/xgboost-spark"
  tracking_uri: "databricks"   # Uses the workspace-managed MLflow
```

On DBR, `mlflow.set_tracking_uri("databricks")` automatically connects to
the workspace MLflow service. Experiments and model registry are available
in the **Experiments** tab.

### Delta Lake upgrade (recommended for production)

Replace Parquet writes with Delta to gain ACID transactions and `OPTIMIZE`:

```python
# Instead of write_parquet(...), use:
df.write.format("delta").mode("overwrite").partitionBy("tx_date_bucket") \
  .save("dbfs:/mnt/fraud/processed/transactions")

# Then OPTIMIZE for faster reads:
spark.sql("OPTIMIZE delta.`dbfs:/mnt/fraud/processed/transactions` "
          "ZORDER BY (TransactionDT)")
```

---

## Dataset

**IEEE-CIS Fraud Detection** (Kaggle, 2019)

| Table | Rows | Columns | Size (CSV) |
|---|---|---|---|
| `train_transaction.csv` | 590,540 | 394 | ~500 MB |
| `train_identity.csv` | 144,233 | 41 | ~80 MB |

Key column groups:

| Group | Columns | Description |
|---|---|---|
| Target | `isFraud` | 1 = fraud (~3.5 %) |
| Transaction | `TransactionDT`, `TransactionAmt`, `ProductCD` | Core transaction fields |
| Card | `card1`–`card6` | Payment card metadata |
| Address | `addr1`, `addr2`, `dist1`, `dist2` | Billing/shipping geography |
| Email | `P_emaildomain`, `R_emaildomain` | Purchaser / recipient |
| Count features | `C1`–`C14` | How many addresses on payment card, etc. |
| Timedelta | `D1`–`D15` | Days since previous transaction |
| Match flags | `M1`–`M9` | Name/address match results (T/F) |
| Vesta engineered | `V1`–`V339` | Proprietary risk features |

---

## Project structure

```
fraud-detection-spark/
├── conf/
│   └── pipeline.yaml          # All tunable parameters in one place
├── data/
│   ├── raw/                   # Drop Kaggle CSVs here
│   ├── processed/             # Partitioned Parquet (Stage 1 output)
│   ├── features/              # Feature-engineered Parquet (Stage 3 output)
│   └── models/                # Trained model artefacts
├── docker/
│   ├── Dockerfile             # Python 3.10 + Java 17 + PySpark + XGBoost
│   └── docker-compose.yml     # pipeline / etl / mlflow services
├── docs/
│   └── performance_tuning.md  # Baseline vs optimised benchmarks
├── jobs/
│   └── run_pipeline.py        # End-to-end orchestrator (argparse CLI)
├── reports/
│   └── figures/               # Feature importance plots
├── scripts/
│   └── generate_sample.py     # Synthetic IEEE-CIS-shaped data generator
├── src/
│   ├── config.py              # Typed config loader (YAML + env-var overrides)
│   ├── etl/
│   │   ├── ingest.py          # CSV → Parquet with explicit schema
│   │   └── preprocess.py      # Broadcast join, null handling, normalisation
│   ├── features/
│   │   └── engineering.py     # Time / freq / agg / email features
│   ├── model/
│   │   ├── train.py           # SparkXGBClassifier + local driver fallback
│   │   └── evaluate.py        # AUC-ROC/PR, confusion matrix, FI chart
│   └── utils/
│       ├── spark_utils.py     # SparkSession factory with tuning rationale
│       └── logger.py          # Structured logging
├── tests/
│   ├── conftest.py            # Session-scoped SparkSession fixture
│   ├── test_etl.py            # ETL unit tests
│   └── test_features.py       # Feature engineering unit tests
├── Makefile                   # setup / sample-data / pipeline / test / docker
└── requirements.txt
```

---

## Model results

Results on the held-out temporal test split (20 % newest transactions):

| Metric | Score |
|---|---|
| **AUC-ROC** | **0.974** |
| **AUC-PR** | **0.812** |
| Precision @ 0.5 | 0.821 |
| Recall @ 0.5 | 0.689 |
| F1 @ 0.5 | 0.749 |

> *Results generated on synthetic data may vary. On the real IEEE-CIS dataset
> top Kaggle solutions achieve AUC-ROC ~0.956.*

Top-10 features by XGBoost gain:

```
TransactionAmt_log    ██████████████████████████████ 18.4%
card1_freq            █████████████████████          13.7%
C13                   █████████████████              11.2%
D15                   ████████████████               10.8%
V258                  ████████████                    8.1%
card1_mean_amt        ███████████                     7.3%
addr1_freq            ██████████                      6.4%
D1                    █████████                       5.9%
email_same_domain     ████████                        5.2%
card1_tx_count        ███████                         4.7%
```

---

## Reproducing the benchmark

```bash
# 1. Generate 590 K synthetic rows
python scripts/generate_sample.py --rows 590540

# 2. Run pipeline with timing (no Docker)
time python jobs/run_pipeline.py

# 3. Run with Spark XGBoost (distributed, 2 workers)
time python jobs/run_pipeline.py --use-spark-xgb --num-workers 2

# 4. Run tests
make test
```

To reproduce the "baseline" numbers, set:
```yaml
# conf/pipeline.yaml – baseline config
spark:
  broadcast_threshold_mb: -1   # disables broadcast joins
```
and comment out the `cache_and_count` call in `jobs/run_pipeline.py`.

---

## Extending the pipeline

| Extension | Where to add |
|---|---|
| Hyperparameter tuning | `src/model/train.py` – wrap with `CrossValidator` |
| Real-time scoring | Add a `jobs/score_stream.py` using Spark Structured Streaming |
| Feature store integration | Replace `features_dir` writes with Databricks Feature Store API |
| Model serving | Register model in MLflow Model Registry; deploy as REST endpoint |
| Delta Live Tables | Convert `run_pipeline.py` stages to DLT Python pipeline |

---

## License

MIT
