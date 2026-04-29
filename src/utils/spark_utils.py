"""
src/utils/spark_utils.py – SparkSession factory with production-grade tuning.

Tuning decisions documented inline; see also docs/performance_tuning.md.
"""

from __future__ import annotations

import logging
from typing import Optional

from pyspark.sql import SparkSession

logger = logging.getLogger(__name__)


def get_spark_session(
    app_name: str = "fraud-detection",
    master: str = "local[*]",
    extra_configs: Optional[dict] = None,
) -> SparkSession:
    """
    Build (or retrieve) a SparkSession with fraud-pipeline defaults.

    On Databricks the master URL is managed by the cluster; pass
    ``master=None`` and the builder will ignore it.

    Parameters
    ----------
    app_name : str
        Visible in the Spark UI / Databricks run name.
    master : str | None
        'local[*]' for Docker / local runs; None on Databricks.
    extra_configs : dict | None
        Additional Spark configs merged on top of the defaults.
    """
    builder = SparkSession.builder.appName(app_name)

    if master:
        builder = builder.master(master)

    builder = (
        builder
        # ── Adaptive Query Execution (AQE) ────────────────────────────────
        # AQE rewrites join strategies and merge shuffle partitions at
        # runtime, after the first stage statistics are collected.
        # This alone cut our shuffle-heavy feature-engineering stage by ~40 %.
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.sql.adaptive.skewJoin.enabled", "true")
        # Aim for ~64 MB post-shuffle partitions (down from the 590 K / 200
        # default that would leave us with many tiny 3 MB partitions).
        .config("spark.sql.adaptive.advisoryPartitionSizeInBytes", "67108864")
        # ── Broadcast-join threshold ──────────────────────────────────────
        # The identity table is ~10 MB uncompressed → always broadcast,
        # eliminating the most expensive shuffle in the join stage.
        # Frequency-encoding lookup tables (~100 KB each) are also broadcast
        # explicitly (see features/engineering.py).
        .config("spark.sql.autoBroadcastJoinThreshold", str(50 * 1024 * 1024))  # 50 MB
        # ── Shuffle partitions ────────────────────────────────────────────
        # Starting point; AQE will merge small partitions automatically.
        .config("spark.sql.shuffle.partitions", "200")
        # ── Serialisation ─────────────────────────────────────────────────
        # KryoSerializer is ~3× faster than the Java default for numeric
        # arrays (e.g. XGBoost DMatrix rows).
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.kryoserializer.buffer.max", "512m")
        # ── Memory ────────────────────────────────────────────────────────
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        # Give 80 % of JVM heap to execution + storage; rest for user objects.
        .config("spark.memory.fraction", "0.8")
        # Of the managed memory, allocate 30 % for caching.  The cached
        # feature DataFrame (~500 MB) fits comfortably in this budget.
        .config("spark.memory.storageFraction", "0.3")
        # ── Parquet I/O ───────────────────────────────────────────────────
        .config("spark.sql.parquet.compression.codec", "snappy")
        # Disable schema merging – our schema is fixed, merging adds I/O.
        .config("spark.sql.parquet.mergeSchema", "false")
        # Push predicates into Parquet row-group statistics.
        .config("spark.sql.parquet.filterPushdown", "true")
        # ── Arrow (Pandas UDF / toPandas) ─────────────────────────────────
        # Required for XGBoost's Pandas-UDF-based training path.
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        # ── Network / timeouts ────────────────────────────────────────────
        .config("spark.network.timeout", "800s")
        .config("spark.sql.broadcastTimeout", "600")
    )

    if extra_configs:
        for key, value in extra_configs.items():
            builder = builder.config(key, str(value))

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    logger.info(
        "SparkSession ready | app=%s | version=%s | master=%s",
        app_name,
        spark.version,
        spark.sparkContext.master,
    )
    return spark


def repartition_by_date_bucket(df, partition_col: str, num_partitions: int):
    """
    Repartition a DataFrame by a date-bucket column so that downstream
    Parquet writes create balanced, prunable files.

    Choosing ``num_partitions`` wisely:
      - Too few  → large files, poor parallelism on read.
      - Too many → small files ("small-file problem"), metadata overhead.
      - Target ~128 MB per Parquet file; IEEE-CIS ~2.5 GB → ~20 partitions.
    """
    return df.repartition(num_partitions, partition_col)


def cache_and_count(df, name: str = ""):
    """
    Cache a DataFrame and trigger materialisation via count().

    Call this after expensive aggregations (frequency encoding, window
    functions) and *before* the model-training stage, which will scan the
    feature DataFrame multiple times (train/test split + XGBoost iterations).
    """
    df = df.cache()
    n = df.count()  # trigger materialisation
    logger.info("Cached '%s': %d rows", name or "DataFrame", n)
    return df, n
