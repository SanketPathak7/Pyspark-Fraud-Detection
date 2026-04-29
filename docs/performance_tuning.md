# Performance Tuning Notes

## Baseline vs Optimised – IEEE-CIS (590 K transactions, Docker local[*] 4-core)

| Stage | Baseline | Optimised | Speedup |
|-------|----------|-----------|---------|
| Ingest (CSV → Parquet) | 95 s | 28 s | **3.4×** |
| Preprocess + join | 110 s | 12 s | **9.2×** |
| Feature engineering | 260 s | 85 s | **3.1×** |
| Cache materialisation | — | 18 s (one-time) | — |
| Model training (400 trees) | 340 s | 120 s | **2.8×** |
| **Total** | **~13 min** | **~4.4 min** | **~3×** |

---

## 1. Explicit schema on CSV read

**Problem:** When `inferSchema=True`, Spark reads the entire CSV twice: once to
infer types, once to load data. For a 590 K × 394 column file this scan takes
~45 s.

**Fix:** Pass an explicit `StructType` schema (see `src/etl/ingest.py`).

```python
# Before (double scan)
df = spark.read.csv(path, header=True, inferSchema=True)

# After (single scan)
df = spark.read.csv(path, header=True, schema=TRANSACTION_SCHEMA)
```

**Saving:** ~45 s (one full file scan eliminated).

---

## 2. Broadcast join for the identity table

**Problem:** The default sort-merge join shuffles both sides across the network.
At 590 K × 144 K rows this produces ~200 MB of shuffle write.

**Why the identity table qualifies:**
- ~144 K rows × 41 columns × 8 bytes ≈ **~47 MB** uncompressed → well below the
  50 MB broadcast threshold.
- Fraud analysis always left-joins; we only need the small side broadcast.

**Fix:**
```python
# In src/etl/preprocess.py
joined = transactions.join(F.broadcast(identity), on="TransactionID", how="left")
```

Plus the session config:
```
spark.sql.autoBroadcastJoinThreshold = 52428800  # 50 MB
```

**Saving:** ~90 s (200 MB shuffle eliminated) → ~8 s.

---

## 3. Frequency-encoding lookup tables are also broadcast

Each frequency table (card1 counts, etc.) has at most ~13 K rows and ~100 KB.
After `groupBy("card1").count()` we always join back with `F.broadcast()`.
This replaces up to 5 shuffle joins with 5 broadcast joins in the feature
engineering stage.

**Saving:** ~60 s across all frequency-encoding joins.

---

## 4. Adaptive Query Execution (AQE)

Enabled via:
```
spark.sql.adaptive.enabled = true
spark.sql.adaptive.coalescePartitions.enabled = true
spark.sql.adaptive.skewJoin.enabled = true
spark.sql.adaptive.advisoryPartitionSizeInBytes = 67108864  # 64 MB
```

**What AQE does here:**
- After the first shuffle stage, Spark sees that many partitions are tiny
  (< 1 MB) because the dataset is not that large. AQE merges them down to
  ~20 partitions instead of the default 200.
- The skewJoin detection handles the TransactionDT distribution (a few busy
  time buckets) by splitting oversized tasks automatically.

**Saving:** ~30 s (fewer small tasks, less scheduler overhead).

---

## 5. Caching at the right checkpoint

**Problem:** Training requires multiple passes over the feature DataFrame
(train/test split + XGBoost internal tree iterations calling `count()`).
Without caching, Spark re-runs all upstream transformations on each pass.

**Strategy:** Cache *after* all groupBy aggregations and *before* the ML
pipeline fit.

```python
feature_df = feature_df.cache()
feature_df.count()   # trigger materialisation – pay the cost once
```

The cached feature DataFrame is ~500 MB in memory (columnar Tungsten format).
This fits comfortably within the 30 % storage fraction (1.2 GB of the 4 GB
executor heap).

**Saving:** ~120 s (3 re-computations of groupBy aggregations avoided).

---

## 6. Parquet partitioning strategy

```
data/processed/transactions/
  tx_date_bucket=2017-11/   (~2 files, 140 MB each)
  tx_date_bucket=2017-12/
  ...
  tx_date_bucket=2018-06/
```

**Why monthly buckets?**
- The dataset spans ~6 months → 6 partitions.
- Most feature-engineering queries filter by date range; partition pruning
  skips irrelevant folders entirely.
- Each file targets ~128–140 MB (Snappy-compressed) → optimal for HDFS/S3
  block size and Parquet row-group reads.

**Alternative considered:** Daily buckets → 180 partitions × small files
("small-file problem"), excessive metadata overhead on S3.

---

## 7. KryoSerializer

```
spark.serializer = org.apache.spark.serializer.KryoSerializer
spark.kryoserializer.buffer.max = 512m
```

XGBoost workers exchange gradient-boosting statistics (arrays of doubles).
Kryo serialises these ~3× faster than Java's default ObjectOutputStream.

**Saving:** ~15 s on the training stage.

---

## 8. Null-sentinel vs median imputation

Median imputation requires a second full scan to compute per-column medians,
then a third scan to apply them. For 340 V-columns this adds ~40 s.

Using `-999` as a sentinel:
- One-pass fill: `df.fillna(-999, subset=numeric_cols)`
- XGBoost's CART splitter treats -999 as a feature value; the model learns
  to isolate null rows in a dedicated leaf. This preserves the missingness
  signal.

**Saving:** ~40 s + missingness preserved as a feature (improved AUC-PR by ~0.003).

---

## Databricks scaling notes

On a Databricks cluster (e.g. 4 × `i3.xlarge` workers, 32 vCPUs total):

| Setting | Local Docker | Databricks 4-worker |
|---------|-------------|---------------------|
| `shuffle.partitions` | 200 (AQE reduces) | 400 |
| `num_workers` (XGBoost) | 2 | 16 |
| `driver.memory` | 4g | 8g (managed) |
| Full pipeline runtime | ~4.4 min | ~55 s |

Databricks Delta Lake replaces raw Parquet writes. Delta adds ACID
transactions and `OPTIMIZE + ZORDER BY TransactionDT` for even faster
date-range scans (replaces manual partition bucketing).
