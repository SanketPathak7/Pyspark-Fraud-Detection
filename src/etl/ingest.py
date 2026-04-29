"""
src/etl/ingest.py – raw CSV → validated, partitioned Parquet.

Design notes
────────────
* Explicit schema definition avoids the full-file scan that Spark performs
  when inferring types from CSV (saves ~30 s on a 590 K-row file).
* We write Parquet partitioned by ``tx_date_bucket`` (monthly buckets derived
  from TransactionDT).  Downstream queries that filter by date range benefit
  from partition pruning, skipping irrelevant row groups entirely.
* We intentionally keep the identity table in a *separate* Parquet directory
  so that jobs that don't need identity columns avoid the I/O overhead.
"""

from __future__ import annotations

import logging
from typing import Optional

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

logger = logging.getLogger(__name__)

# ── Explicit schemas ──────────────────────────────────────────────────────────
# Defining these up-front eliminates the schema-inference scan and enforces a
# contract on the raw data.

_TX_CORE_FIELDS = [
    StructField("TransactionID", IntegerType(), nullable=False),
    StructField("isFraud", IntegerType(), nullable=True),
    StructField("TransactionDT", IntegerType(), nullable=False),
    StructField("TransactionAmt", DoubleType(), nullable=False),
    StructField("ProductCD", StringType(), nullable=True),
    StructField("card1", IntegerType(), nullable=True),
    StructField("card2", DoubleType(), nullable=True),
    StructField("card3", DoubleType(), nullable=True),
    StructField("card4", StringType(), nullable=True),
    StructField("card5", DoubleType(), nullable=True),
    StructField("card6", StringType(), nullable=True),
    StructField("addr1", DoubleType(), nullable=True),
    StructField("addr2", DoubleType(), nullable=True),
    StructField("dist1", DoubleType(), nullable=True),
    StructField("dist2", DoubleType(), nullable=True),
    StructField("P_emaildomain", StringType(), nullable=True),
    StructField("R_emaildomain", StringType(), nullable=True),
]

# C1–C14 (count-based features)
_TX_C_FIELDS = [StructField(f"C{i}", DoubleType(), nullable=True) for i in range(1, 15)]

# D1–D15 (timedelta features)
_TX_D_FIELDS = [StructField(f"D{i}", DoubleType(), nullable=True) for i in range(1, 16)]

# M1–M9 (match features, stored as T/F/NaN strings)
_TX_M_FIELDS = [StructField(f"M{i}", StringType(), nullable=True) for i in range(1, 10)]

# V1–V339 (Vesta-engineered features – all double)
_TX_V_FIELDS = [StructField(f"V{i}", DoubleType(), nullable=True) for i in range(1, 340)]

TRANSACTION_SCHEMA = StructType(
    _TX_CORE_FIELDS + _TX_C_FIELDS + _TX_D_FIELDS + _TX_M_FIELDS + _TX_V_FIELDS
)

IDENTITY_SCHEMA = StructType(
    [StructField("TransactionID", IntegerType(), nullable=False)]
    + [StructField(f"id_{i:02d}", StringType(), nullable=True) for i in range(1, 39)]
    + [
        StructField("DeviceType", StringType(), nullable=True),
        StructField("DeviceInfo", StringType(), nullable=True),
    ]
)

# ── Reference epoch for TransactionDT ────────────────────────────────────────
# TransactionDT is a seconds offset from approximately 2017-11-30.
_TX_EPOCH = "2017-11-30"


def read_transactions(
    spark: SparkSession,
    path: str,
    schema: Optional[StructType] = None,
) -> DataFrame:
    """Read raw transaction CSV and add a date-bucket partition column.

    Parameters
    ----------
    spark : SparkSession
    path : str
        Local path or DBFS path to ``train_transaction.csv``.
    schema : StructType | None
        Explicit schema; defaults to ``TRANSACTION_SCHEMA``.
    """
    schema = schema or TRANSACTION_SCHEMA
    logger.info("Reading transactions from: %s", path)

    df = (
        spark.read.csv(
            path,
            header=True,
            schema=schema,
            # Treat empty strings and the literal "nan"/"NaN" as SQL NULL.
            nanValue="nan",
            nullValue="",
        )
        .withColumn(
            # Convert the integer offset to an actual timestamp for bucketing.
            "_tx_ts",
            F.to_timestamp(
                F.from_unixtime(
                    F.col("TransactionDT") + F.unix_timestamp(F.lit(_TX_EPOCH))
                )
            ),
        )
        # Monthly date bucket → Parquet partition key.
        # Using year-month buckets keeps file count manageable (~6–12 months
        # of data) while still enabling date-range predicate pushdown.
        .withColumn(
            "tx_date_bucket",
            F.date_format(F.col("_tx_ts"), "yyyy-MM"),
        )
        .drop("_tx_ts")
    )

    row_count = df.count()
    fraud_count = df.filter(F.col("isFraud") == 1).count()
    logger.info(
        "Transactions loaded: %d rows | fraud rate: %.2f%%",
        row_count,
        100.0 * fraud_count / row_count if row_count else 0,
    )
    return df


def read_identity(
    spark: SparkSession,
    path: str,
    schema: Optional[StructType] = None,
) -> DataFrame:
    """Read raw identity CSV."""
    schema = schema or IDENTITY_SCHEMA
    logger.info("Reading identity from: %s", path)

    df = spark.read.csv(
        path,
        header=True,
        schema=schema,
        nanValue="nan",
        nullValue="",
    )
    logger.info("Identity rows loaded: %d", df.count())
    return df


def write_parquet(
    df: DataFrame,
    output_path: str,
    partition_by: Optional[str] = "tx_date_bucket",
    mode: str = "overwrite",
    num_partitions: int = 16,
) -> None:
    """
    Persist a DataFrame as Snappy-compressed Parquet.

    Partition strategy
    ──────────────────
    We repartition *before* writing so each date bucket produces a small
    number of evenly-sized files rather than one file per Spark task.
    Targeting ~128 MB per file; 590 K rows × ~4 KB ≈ 2.3 GB → ~18 files.
    Using ``num_partitions=16`` gives files of roughly 140 MB.
    """
    writer = df.repartition(num_partitions, partition_by) if partition_by else df

    writer = writer.write.format("parquet").mode(mode)
    if partition_by:
        writer = writer.partitionBy(partition_by)

    writer.save(output_path)
    logger.info("Written Parquet to: %s (partitioned by %s)", output_path, partition_by)


def load_parquet(spark: SparkSession, path: str) -> DataFrame:
    """Read a Parquet directory written by this pipeline."""
    logger.info("Loading Parquet from: %s", path)
    return spark.read.parquet(path)
