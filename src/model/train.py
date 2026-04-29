"""
src/model/train.py – XGBoost training on Spark.

Two training modes
──────────────────
``SparkXGBClassifier`` (distributed, default)
    Uses the xgboost.spark integration (XGBoost ≥ 2.0).  Workers share
    data via Rabit collective communication.  Use this on Databricks with
    ``num_workers`` matching the number of executor cores available.

``train_xgb_local`` (driver-only fallback)
    Collects the feature vectors to the driver and trains with the
    standard xgboost Python API.  Suitable for local Docker runs where the
    full dataset fits in driver memory.  The saved model is identical and
    can be loaded for batch scoring on Spark via pandas_udf.

Class imbalance
───────────────
IEEE-CIS fraud rate ≈ 3.5 %.  ``scale_pos_weight`` = neg / pos ≈ 27.6
is passed to XGBoost to up-weight the minority class.  This is equivalent
to oversampling positives but without the memory overhead.

MLflow tracking
───────────────
All hyperparameters, metrics, and the trained model are logged to MLflow.
On Databricks this writes to the managed MLflow service automatically.
Locally it writes to the ``mlruns/`` directory.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional, Tuple

import mlflow
import mlflow.xgboost
import xgboost as xgb
from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

logger = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _compute_scale_pos_weight(df: DataFrame, label_col: str = "isFraud") -> float:
    """
    scale_pos_weight = count(negatives) / count(positives).

    XGBoost uses this to assign higher gradient weight to positive examples,
    which improves recall on the minority (fraud) class.
    """
    counts = (
        df.groupBy(label_col)
          .count()
          .collect()
    )
    count_map = {row[label_col]: row["count"] for row in counts}
    neg = count_map.get(0, 1)
    pos = count_map.get(1, 1)
    ratio = neg / pos
    logger.info("Class counts → neg: %d  pos: %d  scale_pos_weight: %.2f", neg, pos, ratio)
    return ratio


def temporal_train_test_split(
    df: DataFrame,
    test_fraction: float = 0.2,
    label_col: str = "isFraud",
    date_col: str = "tx_date_bucket",
) -> Tuple[DataFrame, DataFrame]:
    """
    Split into train / test using a temporal cut-off.

    A temporal split (older data = train, newer data = test) is more
    realistic than a random split because it mirrors production, where the
    model is always scoring future transactions.

    We determine the cut-off by finding the date bucket at the
    ``(1 - test_fraction)`` percentile of the sorted date buckets.
    """
    buckets = sorted(
        [row[date_col] for row in df.select(date_col).distinct().collect()]
    )
    cut_idx = int(len(buckets) * (1 - test_fraction))
    cut_bucket = buckets[cut_idx]

    train = df.filter(F.col(date_col) < cut_bucket)
    test = df.filter(F.col(date_col) >= cut_bucket)

    logger.info(
        "Temporal split at '%s' → train: %d rows | test: %d rows",
        cut_bucket, train.count(), test.count(),
    )
    return train, test


# ── Distributed training (SparkXGBClassifier) ─────────────────────────────────

def train_xgb_spark(
    train_df: DataFrame,
    xgb_params: dict,
    features_col: str = "features",
    label_col: str = "isFraud",
    num_workers: int = 2,
) -> "xgboost.spark.SparkXGBClassifierModel":          # noqa: F821
    """
    Train XGBoost using the native Spark integration.

    ``num_workers`` should be set to (executor_count × cores_per_executor)
    on a Databricks cluster.  For local[*] keep it at 1 or 2.
    """
    try:
        from xgboost.spark import SparkXGBClassifier
    except ImportError as exc:
        raise RuntimeError(
            "xgboost.spark not found. Install xgboost>=2.0.0."
        ) from exc

    scale_pos_weight = _compute_scale_pos_weight(train_df, label_col)

    clf = SparkXGBClassifier(
        features_col=features_col,
        label_col=label_col,
        num_workers=num_workers,
        scale_pos_weight=scale_pos_weight,
        **xgb_params,
    )

    logger.info("Fitting SparkXGBClassifier with %d workers …", num_workers)
    model = clf.fit(train_df)
    logger.info("SparkXGBClassifier fit complete.")
    return model


# ── Driver-side training (fallback / local mode) ──────────────────────────────

def train_xgb_local(
    train_df: DataFrame,
    xgb_params: dict,
    features_col: str = "features",
    label_col: str = "isFraud",
) -> xgb.XGBClassifier:
    """
    Collect feature vectors to driver and train with standard XGBoost.

    Suitable for local Docker runs; identical model format to Spark path.
    For datasets > 5 M rows, use ``train_xgb_spark`` instead.
    """
    import numpy as np
    from pyspark.ml.linalg import SparseVector, DenseVector

    logger.info("Collecting training data to driver …")
    rows = train_df.select(features_col, label_col).collect()

    def to_array(v):
        if isinstance(v, (DenseVector, SparseVector)):
            return v.toArray()
        return np.array(v)

    X = np.vstack([to_array(row[features_col]) for row in rows])
    y = np.array([row[label_col] for row in rows])

    scale_pos_weight = (y == 0).sum() / max((y == 1).sum(), 1)

    clf = xgb.XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",          # fast for tabular data
        device="cpu",
        **xgb_params,
    )
    logger.info("Fitting XGBClassifier on %d samples …", len(y))
    clf.fit(X, y)
    logger.info("Local XGBClassifier fit complete.")
    return clf


# ── MLflow-wrapped training entry point ──────────────────────────────────────

def train_and_log(
    train_df: DataFrame,
    pipeline_model: PipelineModel,
    xgb_params: dict,
    output_dir: str,
    experiment_name: str = "/fraud-detection/xgboost-spark",
    tracking_uri: str = "mlruns",
    use_spark_xgb: bool = False,
    num_workers: int = 2,
    label_col: str = "isFraud",
) -> str:
    """
    Full training entry point with MLflow logging.

    Returns the MLflow run ID.

    Parameters
    ----------
    train_df : DataFrame
        Pre-processed and feature-engineered training split (already cached).
    pipeline_model : PipelineModel
        Fitted Spark ML pipeline (StringIndexer + VectorAssembler).
    xgb_params : dict
        XGBoost hyperparameters from config.
    output_dir : str
        Directory to save the trained model artifact.
    use_spark_xgb : bool
        If True, use SparkXGBClassifier; otherwise use local driver training.
    """
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        logger.info("MLflow run started: %s", run_id)

        mlflow.log_params(xgb_params)
        mlflow.log_param("use_spark_xgb", use_spark_xgb)
        mlflow.log_param("num_workers", num_workers if use_spark_xgb else 1)

        # Transform features through the ML pipeline
        train_features = pipeline_model.transform(train_df)

        if use_spark_xgb:
            model = train_xgb_spark(
                train_features,
                xgb_params=xgb_params,
                num_workers=num_workers,
                label_col=label_col,
            )
            model_path = str(Path(output_dir) / "spark_xgb_model")
            model.write().overwrite().save(model_path)
            mlflow.log_artifact(model_path, artifact_path="model")
        else:
            model = train_xgb_local(
                train_features,
                xgb_params=xgb_params,
                label_col=label_col,
            )
            model_path = str(Path(output_dir) / "local_xgb_model.json")
            model.save_model(model_path)
            mlflow.xgboost.log_model(model, artifact_path="model")
            mlflow.log_artifact(model_path)

        logger.info("Model saved to: %s", model_path)

    return run_id


def load_local_model(model_path: str) -> xgb.XGBClassifier:
    """Load a previously saved local XGBClassifier."""
    clf = xgb.XGBClassifier()
    clf.load_model(model_path)
    return clf
