"""
jobs/run_pipeline.py – end-to-end pipeline orchestrator.

Stages
──────
1. Ingest      raw CSV → partitioned Parquet
2. Preprocess  Parquet → broadcast-join + null-handling
3. Engineer    Parquet → full feature set (time / freq / agg / email)
4. Cache       materialise the feature DataFrame in Spark memory
5. Train       temporal split → XGBoost
6. Evaluate    AUC-ROC, AUC-PR, precision, recall, F1
7. Report      feature importance chart + MLflow metrics

Usage (Docker / local)
──────────────────────
  python jobs/run_pipeline.py [--skip-ingest] [--use-spark-xgb]

Usage (Databricks)
──────────────────
  In a Databricks notebook or as a Databricks Job, run:

    %run /path/to/jobs/run_pipeline  # or dbutils.notebook.run(...)

  Set DATABRICKS_RUNTIME=1 to skip master URL configuration.

Environment variables
─────────────────────
  FRAUD_SPARK_DRIVER_MEMORY   Override driver memory (default: 4g)
  FRAUD_SPARK_EXECUTOR_MEMORY Override executor memory (default: 4g)
  FRAUD_PATHS_RAW_DIR         Override raw data directory
  DATABRICKS_RUNTIME          Set to 1 when running on Databricks
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time

# Allow running from project root without installing the package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import cfg
from src.etl.ingest import (
    load_parquet,
    read_identity,
    read_transactions,
    write_parquet,
)
from src.etl.preprocess import preprocess
from src.features.engineering import build_ml_pipeline, engineer_features
from src.model.evaluate import (
    collect_test_arrays,
    evaluate_local,
    log_metrics_to_mlflow,
    plot_feature_importance,
)
from src.model.train import (
    load_local_model,
    temporal_train_test_split,
    train_and_log,
)
from src.utils.logger import get_logger
from src.utils.spark_utils import cache_and_count, get_spark_session

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fraud Detection Pipeline")
    p.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Skip CSV ingest and load from existing processed Parquet.",
    )
    p.add_argument(
        "--skip-features",
        action="store_true",
        help="Skip feature engineering and load from existing feature store.",
    )
    p.add_argument(
        "--use-spark-xgb",
        action="store_true",
        default=False,
        help="Use SparkXGBClassifier (distributed). Default: local driver training.",
    )
    p.add_argument(
        "--num-workers",
        type=int,
        default=cfg.model.xgb.num_workers,
        help="Number of XGBoost workers (only used with --use-spark-xgb).",
    )
    return p.parse_args()


def stage(name: str):
    """Simple context manager that logs stage timing."""
    import contextlib

    @contextlib.contextmanager
    def _stage():
        logger.info("=" * 60)
        logger.info("STAGE: %s", name)
        logger.info("=" * 60)
        t0 = time.perf_counter()
        yield
        elapsed = time.perf_counter() - t0
        logger.info("STAGE '%s' completed in %.1f s", name, elapsed)

    return _stage()


def main() -> None:
    args = parse_args()

    on_databricks = bool(os.environ.get("DATABRICKS_RUNTIME"))
    master = None if on_databricks else cfg.spark.master

    # ── 1. SparkSession ───────────────────────────────────────────────────────
    spark = get_spark_session(
        app_name=cfg.spark.app_name,
        master=master,
        extra_configs={
            "spark.driver.memory": cfg.spark.driver_memory,
            "spark.executor.memory": cfg.spark.executor_memory,
            "spark.sql.shuffle.partitions": cfg.spark.shuffle_partitions,
        },
    )

    # ── 2. Ingest ─────────────────────────────────────────────────────────────
    if not args.skip_ingest:
        with stage("INGEST"):
            transactions = read_transactions(spark, cfg.paths.transaction_csv)
            identity = read_identity(spark, cfg.paths.identity_csv)
            write_parquet(
                transactions,
                output_path=cfg.paths.processed_transactions,
                partition_by=cfg.etl.transaction_partition_col,
                num_partitions=cfg.etl.transaction_num_partitions,
            )
    else:
        logger.info("Skipping ingest – loading from Parquet.")
        transactions = load_parquet(spark, cfg.paths.processed_transactions)
        identity = read_identity(spark, cfg.paths.identity_csv)

    # ── 3. Preprocess ─────────────────────────────────────────────────────────
    with stage("PREPROCESS"):
        clean_df = preprocess(
            transactions,
            identity,
            null_sentinel=cfg.etl.null_sentinel,
        )

    # ── 4. Feature Engineering ────────────────────────────────────────────────
    if not args.skip_features:
        with stage("FEATURE ENGINEERING"):
            feature_df = engineer_features(
                clean_df,
                freq_encode_cols=cfg.features.freq_encode_cols,
                agg_groupby_cols=cfg.features.agg_groupby_cols,
            )
            # Cache *after* all expensive aggregations, before model training.
            # This avoids re-computing groupBy aggregations during the
            # train/test split and XGBoost iterations.
            feature_df, n_rows = cache_and_count(feature_df, name="feature_store")

            write_parquet(
                feature_df,
                output_path=cfg.paths.feature_store,
                partition_by=cfg.etl.transaction_partition_col,
                num_partitions=cfg.etl.transaction_num_partitions,
            )
    else:
        logger.info("Skipping feature engineering – loading from feature store.")
        feature_df = load_parquet(spark, cfg.paths.feature_store)
        feature_df, n_rows = cache_and_count(feature_df, name="feature_store")

    # ── 5. ML Pipeline (StringIndexer + VectorAssembler) ─────────────────────
    with stage("BUILD ML PIPELINE"):
        train_df, test_df = temporal_train_test_split(
            feature_df,
            test_fraction=cfg.model.test_size,
            label_col=cfg.model.label_col,
        )

        ml_pipeline = build_ml_pipeline()
        pipeline_model = ml_pipeline.fit(train_df)

        # Persist the pipeline model so it can be used for batch scoring
        pipeline_path = str(cfg.paths.models_dir / "feature_pipeline")
        pipeline_model.write().overwrite().save(pipeline_path)
        logger.info("Feature pipeline saved to: %s", pipeline_path)

    # ── 6. Train ──────────────────────────────────────────────────────────────
    with stage("TRAIN"):
        xgb_params = {
            "max_depth": cfg.model.xgb.max_depth,
            "n_estimators": cfg.model.xgb.n_estimators,
            "learning_rate": cfg.model.xgb.learning_rate,
            "subsample": cfg.model.xgb.subsample,
            "colsample_bytree": cfg.model.xgb.colsample_bytree,
            "min_child_weight": cfg.model.xgb.min_child_weight,
            "gamma": cfg.model.xgb.gamma,
            "eval_metric": cfg.model.xgb.eval_metric,
            "early_stopping_rounds": cfg.model.xgb.early_stopping_rounds,
        }

        run_id = train_and_log(
            train_df=train_df,
            pipeline_model=pipeline_model,
            xgb_params=xgb_params,
            output_dir=str(cfg.paths.models_dir),
            experiment_name=cfg.mlflow.experiment_name,
            tracking_uri=cfg.mlflow.tracking_uri,
            use_spark_xgb=args.use_spark_xgb,
            num_workers=args.num_workers,
            label_col=cfg.model.label_col,
        )
        logger.info("Training complete. MLflow run ID: %s", run_id)

    # ── 7. Evaluate ───────────────────────────────────────────────────────────
    with stage("EVALUATE"):
        test_features = pipeline_model.transform(test_df)

        model_json = str(cfg.paths.models_dir / "local_xgb_model.json")
        if os.path.exists(model_json):
            model = load_local_model(model_json)
            X_test, y_test = collect_test_arrays(
                test_features,
                features_col=cfg.model.features_col,
                label_col=cfg.model.label_col,
            )
            metrics = evaluate_local(model, X_test, y_test)
            log_metrics_to_mlflow(metrics, run_id=run_id)
            plot_feature_importance(
                model,
                output_path=str(cfg.paths.reports_dir / "figures" / "feature_importance.png"),
            )
        else:
            logger.warning(
                "Local model file not found at %s – skipping local evaluation.",
                model_json,
            )

    logger.info("Pipeline finished. MLflow run: %s", run_id)


if __name__ == "__main__":
    main()
