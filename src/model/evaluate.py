"""
src/model/evaluate.py – model evaluation and reporting.

Metrics produced
────────────────
• AUC-ROC      – primary ranking metric; less sensitive to class imbalance.
• AUC-PR       – more informative than AUC-ROC when positives are rare (~3.5 %).
• Precision    – of all flagged transactions, how many are actually fraud.
• Recall       – of all fraud transactions, how many are caught.
• F1           – harmonic mean of precision and recall.
• Confusion matrix at threshold = 0.5.

Feature importance is extracted from the trained XGBClassifier and saved
as a horizontal bar chart (reports/figures/feature_importance.png).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Dict, Optional, Union

import mlflow
import numpy as np
import xgboost as xgb
from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

logger = logging.getLogger(__name__)


def evaluate_spark(
    predictions: DataFrame,
    label_col: str = "isFraud",
    raw_prediction_col: str = "rawPrediction",
    probability_col: str = "probability",
) -> Dict[str, float]:
    """
    Compute classification metrics on a Spark predictions DataFrame.

    ``predictions`` is produced by ``PipelineModel.transform(test_df)`` when
    using SparkXGBClassifier.
    """
    roc_evaluator = BinaryClassificationEvaluator(
        labelCol=label_col,
        rawPredictionCol=raw_prediction_col,
        metricName="areaUnderROC",
    )
    pr_evaluator = BinaryClassificationEvaluator(
        labelCol=label_col,
        rawPredictionCol=raw_prediction_col,
        metricName="areaUnderPR",
    )

    auc_roc = roc_evaluator.evaluate(predictions)
    auc_pr = pr_evaluator.evaluate(predictions)

    # Precision / recall / F1 at threshold = 0.5
    tp = predictions.filter(
        (F.col("prediction") == 1) & (F.col(label_col) == 1)
    ).count()
    fp = predictions.filter(
        (F.col("prediction") == 1) & (F.col(label_col) == 0)
    ).count()
    fn = predictions.filter(
        (F.col("prediction") == 0) & (F.col(label_col) == 1)
    ).count()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)

    metrics = {
        "auc_roc": auc_roc,
        "auc_pr": auc_pr,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

    logger.info(
        "Evaluation → AUC-ROC: %.4f  AUC-PR: %.4f  Precision: %.4f  "
        "Recall: %.4f  F1: %.4f",
        auc_roc, auc_pr, precision, recall, f1,
    )
    return metrics


def evaluate_local(
    model: xgb.XGBClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, float]:
    """
    Compute classification metrics for a locally trained XGBClassifier.
    """
    from sklearn.metrics import (
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "auc_roc": float(roc_auc_score(y_test, y_prob)),
        "auc_pr": float(average_precision_score(y_test, y_prob)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
    }

    logger.info(
        "Evaluation → AUC-ROC: %(auc_roc).4f  AUC-PR: %(auc_pr).4f  "
        "Precision: %(precision).4f  Recall: %(recall).4f  F1: %(f1).4f",
        metrics,
    )
    return metrics


def collect_test_arrays(
    test_df: DataFrame,
    features_col: str = "features",
    label_col: str = "isFraud",
):
    """Collect test DataFrame to numpy arrays for sklearn/local evaluation."""
    from pyspark.ml.linalg import DenseVector, SparseVector

    rows = test_df.select(features_col, label_col).collect()

    def to_array(v):
        if isinstance(v, (DenseVector, SparseVector)):
            return v.toArray()
        return np.array(v)

    X = np.vstack([to_array(r[features_col]) for r in rows])
    y = np.array([r[label_col] for r in rows])
    return X, y


def plot_feature_importance(
    model: xgb.XGBClassifier,
    output_path: str = "reports/figures/feature_importance.png",
    top_n: int = 30,
) -> None:
    """Save a horizontal bar chart of the top-N XGBoost feature importances."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed – skipping importance plot.")
        return

    os.makedirs(Path(output_path).parent, exist_ok=True)

    scores = model.get_booster().get_score(importance_type="gain")
    if not scores:
        logger.warning("No feature importance scores available.")
        return

    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    features, values = zip(*sorted_scores)

    fig, ax = plt.subplots(figsize=(10, max(6, top_n // 3)))
    ax.barh(range(len(features)), values[::-1], color="#2c7bb6")
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels(features[::-1], fontsize=9)
    ax.set_xlabel("Gain")
    ax.set_title(f"XGBoost Feature Importance (top {top_n})")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Feature importance plot saved: %s", output_path)


def log_metrics_to_mlflow(metrics: Dict[str, float], run_id: Optional[str] = None) -> None:
    """Log a metrics dict to an active (or specified) MLflow run."""
    if run_id:
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(metrics)
    else:
        mlflow.log_metrics(metrics)
    logger.info("Metrics logged to MLflow: %s", metrics)
