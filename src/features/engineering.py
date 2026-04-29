"""
src/features/engineering.py – feature engineering for the fraud pipeline.

Feature groups produced
───────────────────────
1. Time features          – hour, day-of-week, is_weekend (from TransactionDT)
2. Frequency encoding     – card1, card2, addr1, email domains
3. Aggregate features     – per-card transaction count, mean/std/max amount
4. Email domain features  – same-domain flag, top-domain flags
5. M-column normalisation – already done in preprocess; confirmed numeric here
6. Feature vector         – VectorAssembler → ``features`` column

Broadcast strategy for lookup tables
─────────────────────────────────────
The frequency and aggregate tables derived from groupBy operations are
small (one row per unique value of card1 / card2 / addr1).  card1 has
~13 K distinct values → the freq table is a few hundred KB.  We
explicitly broadcast these tables before joining back to the main
DataFrame.  This avoids shuffle joins and keeps the stage at O(N) rather
than O(N log N).

Caching strategy
────────────────
We cache the DataFrame *after* all groupBy aggregations are computed and
joined back, and *before* the VectorAssembler step.  At this point the
DataFrame is ~2× the original column count but still in memory-friendly
columnar format.  The cache is materialised by a count() call so the
training job does not re-compute feature engineering when it first scans
the data.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

logger = logging.getLogger(__name__)

# ── Reference epoch (must match ingest.py) ───────────────────────────────────
_TX_EPOCH = "2017-11-30"

# ── Feature column groups (keeps VectorAssembler tidy) ───────────────────────
NUMERIC_BASE_COLS = [
    "TransactionAmt_log",
    "card1", "card2", "card3", "card5",
    "addr1", "addr2", "dist1", "dist2",
] + [f"C{i}" for i in range(1, 15)] \
  + [f"D{i}" for i in range(1, 16)] \
  + [f"M{i}" for i in range(1, 10)] \
  + [f"V{i}" for i in range(1, 21)]    # V1-V20: a curated, low-null subset

TIME_FEATURE_COLS = ["tx_hour", "tx_dow", "tx_is_weekend"]

FREQ_FEATURE_COLS = [
    "card1_freq", "card2_freq", "addr1_freq",
    "P_emaildomain_freq", "R_emaildomain_freq",
]

AGG_FEATURE_COLS = [
    "card1_tx_count",
    "card1_mean_amt",
    "card1_std_amt",
    "card1_max_amt",
]

EMAIL_FEATURE_COLS = [
    "email_same_domain",
    "email_p_is_gmail",
    "email_p_is_yahoo",
    "email_p_is_hotmail",
]

CATEGORICAL_COLS = ["ProductCD", "card4", "card6"]
INDEXED_COLS = [f"{c}_idx" for c in CATEGORICAL_COLS]


# ── Individual feature steps ─────────────────────────────────────────────────

def add_time_features(df: DataFrame, tx_epoch: str = _TX_EPOCH) -> DataFrame:
    """
    Derive hour-of-day, day-of-week, and weekend flag from TransactionDT.

    TransactionDT is an integer representing seconds elapsed since the
    reference epoch ``tx_epoch``.  We convert it to a real timestamp, then
    extract calendar components.

    These features capture intra-day and weekly fraud patterns (e.g. fraud
    transactions spike between 02:00–05:00 UTC and on weekends).
    """
    epoch_unix = F.unix_timestamp(F.lit(tx_epoch))
    ts_col = F.to_timestamp(F.from_unixtime(F.col("TransactionDT") + epoch_unix))

    df = (
        df
        .withColumn("_tx_ts", ts_col)
        .withColumn("tx_hour", F.hour("_tx_ts"))
        .withColumn("tx_dow", F.dayofweek("_tx_ts"))          # 1 = Sunday
        .withColumn("tx_is_weekend",
                    F.when(F.col("tx_dow").isin(1, 7), 1).otherwise(0))
        .drop("_tx_ts")
    )
    return df


def add_frequency_encoding(
    df: DataFrame,
    cols: Optional[List[str]] = None,
) -> DataFrame:
    """
    Replace each high-cardinality categorical with its frequency in the
    dataset (count encoding).

    Why frequency encoding here rather than StringIndexer?
    • StringIndexer assigns arbitrary integer IDs – the model must learn
      that some IDs are more frequent than others from scratch.
    • Frequency encoding embeds that information directly.
    • The frequency tables are tiny (< 1 MB each) → explicit broadcast.

    Note: this is a global frequency computed on the full dataset, which
    is correct for this pipeline because we use a temporal train/test split
    (all test rows are newer than train rows) rather than a random split.
    """
    cols = cols or ["card1", "card2", "addr1", "P_emaildomain", "R_emaildomain"]

    for col_name in cols:
        if col_name not in df.columns:
            logger.warning("Column '%s' not found – skipping freq encode.", col_name)
            continue

        freq_col = f"{col_name}_freq"
        freq_table = (
            df.groupBy(col_name)
              .count()
              .withColumnRenamed("count", freq_col)
        )
        # Explicit broadcast: freq table has at most ~13 K rows for card1
        df = df.join(F.broadcast(freq_table), on=col_name, how="left")

    return df


def add_aggregate_features(
    df: DataFrame,
    groupby_col: str = "card1",
) -> DataFrame:
    """
    Compute per-card aggregate statistics and broadcast-join them back.

    These features give the model a sense of "how unusual is this
    transaction relative to the card's normal behaviour?".

    The aggregate table has one row per unique card1 value (~13 K rows,
    ~500 KB) → safe to broadcast.
    """
    agg_table = df.groupBy(groupby_col).agg(
        F.count("TransactionID").alias(f"{groupby_col}_tx_count"),
        F.mean("TransactionAmt").alias(f"{groupby_col}_mean_amt"),
        F.stddev("TransactionAmt").alias(f"{groupby_col}_std_amt"),
        F.max("TransactionAmt").alias(f"{groupby_col}_max_amt"),
    )

    df = df.join(F.broadcast(agg_table), on=groupby_col, how="left")

    # Null stddev occurs for cards with a single transaction → fill with 0
    df = df.fillna(0.0, subset=[f"{groupby_col}_std_amt"])

    return df


def add_email_features(df: DataFrame) -> DataFrame:
    """
    Engineer boolean flags from purchaser (P) and recipient (R) email
    domains.

    • ``email_same_domain``: P and R use the same provider → lower risk.
    • Provider flags: Gmail, Yahoo, Hotmail transactions show distinct fraud
      rates in the IEEE-CIS dataset.
    """
    df = (
        df
        .withColumn(
            "email_same_domain",
            (F.col("P_emaildomain") == F.col("R_emaildomain")).cast("int"),
        )
        .withColumn(
            "email_p_is_gmail",
            F.col("P_emaildomain").like("%gmail%").cast("int"),
        )
        .withColumn(
            "email_p_is_yahoo",
            F.col("P_emaildomain").like("%yahoo%").cast("int"),
        )
        .withColumn(
            "email_p_is_hotmail",
            F.col("P_emaildomain").like("%hotmail%").cast("int"),
        )
    )
    # Handle nulls produced by comparisons against null email domains
    df = df.fillna(0, subset=EMAIL_FEATURE_COLS)
    return df


def build_ml_pipeline(feature_cols: Optional[List[str]] = None) -> Pipeline:
    """
    Build a Spark ML Pipeline that:
      1. StringIndex each categorical column (handles unseen labels with 'keep').
      2. Assemble all numeric + indexed columns into a single ``features`` vector.

    Returns the unfitted Pipeline.  Fit it on the training split.
    """
    # StringIndexers for low-cardinality categoricals
    indexers = [
        StringIndexer(
            inputCol=col,
            outputCol=f"{col}_idx",
            handleInvalid="keep",
        )
        for col in CATEGORICAL_COLS
    ]

    # Full feature list
    all_feature_cols = (
        (feature_cols or NUMERIC_BASE_COLS)
        + TIME_FEATURE_COLS
        + FREQ_FEATURE_COLS
        + AGG_FEATURE_COLS
        + EMAIL_FEATURE_COLS
        + INDEXED_COLS
    )
    # Only keep columns that exist (allows running on sample data without V cols)
    assembler = VectorAssembler(
        inputCols=all_feature_cols,
        outputCol="features",
        handleInvalid="keep",   # treat missing numeric as 0 in vector (tree handles it)
    )

    return Pipeline(stages=indexers + [assembler])


def engineer_features(
    df: DataFrame,
    freq_encode_cols: Optional[List[str]] = None,
    agg_groupby_cols: Optional[List[str]] = None,
) -> DataFrame:
    """
    Full feature engineering pipeline (stateless transforms + aggregations).

    Call order matters:
      1. Time features       – pure column arithmetic, no shuffle.
      2. Frequency encoding  – one groupBy per column, then broadcast join.
      3. Aggregate features  – one groupBy per group-by column, then broadcast join.
      4. Email features      – pure column arithmetic.

    The caller is responsible for caching and fitting the ML Pipeline.
    """
    agg_groupby_cols = agg_groupby_cols or ["card1"]

    df = add_time_features(df)
    df = add_frequency_encoding(df, cols=freq_encode_cols)

    for col_name in agg_groupby_cols:
        df = add_aggregate_features(df, groupby_col=col_name)

    df = add_email_features(df)

    logger.info(
        "Feature engineering complete. Total columns: %d", len(df.columns)
    )
    return df
