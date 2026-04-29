"""
tests/test_features.py – unit tests for feature engineering.
"""

from __future__ import annotations

import pytest
from pyspark.sql import functions as F

from src.etl.preprocess import preprocess
from src.features.engineering import (
    add_aggregate_features,
    add_email_features,
    add_frequency_encoding,
    add_time_features,
    build_ml_pipeline,
    engineer_features,
)


class TestAddTimeFeatures:
    def test_adds_expected_columns(self, sample_transactions):
        result = add_time_features(sample_transactions)
        for col in ("tx_hour", "tx_dow", "tx_is_weekend"):
            assert col in result.columns

    def test_hour_in_valid_range(self, sample_transactions):
        result = add_time_features(sample_transactions)
        min_h, max_h = result.agg(F.min("tx_hour"), F.max("tx_hour")).collect()[0]
        assert 0 <= min_h <= 23
        assert 0 <= max_h <= 23

    def test_dow_in_valid_range(self, sample_transactions):
        result = add_time_features(sample_transactions)
        min_d, max_d = result.agg(F.min("tx_dow"), F.max("tx_dow")).collect()[0]
        assert 1 <= min_d <= 7
        assert 1 <= max_d <= 7

    def test_is_weekend_is_binary(self, sample_transactions):
        result = add_time_features(sample_transactions)
        distinct = {row[0] for row in result.select("tx_is_weekend").distinct().collect()}
        assert distinct.issubset({0, 1})


class TestAddFrequencyEncoding:
    def test_adds_freq_column(self, sample_transactions):
        result = add_frequency_encoding(sample_transactions, cols=["card1"])
        assert "card1_freq" in result.columns

    def test_freq_is_positive(self, sample_transactions):
        result = add_frequency_encoding(sample_transactions, cols=["card1"])
        min_freq = result.agg(F.min("card1_freq")).collect()[0][0]
        assert min_freq >= 1

    def test_skips_missing_column(self, sample_transactions):
        """Should not raise for non-existent columns."""
        result = add_frequency_encoding(sample_transactions, cols=["nonexistent_col"])
        assert "nonexistent_col_freq" not in result.columns


class TestAddAggregateFeatures:
    def test_adds_agg_columns(self, sample_transactions):
        result = add_aggregate_features(sample_transactions, groupby_col="card1")
        for col in ("card1_tx_count", "card1_mean_amt", "card1_std_amt", "card1_max_amt"):
            assert col in result.columns

    def test_tx_count_positive(self, sample_transactions):
        result = add_aggregate_features(sample_transactions, groupby_col="card1")
        min_count = result.agg(F.min("card1_tx_count")).collect()[0][0]
        assert min_count >= 1

    def test_std_amt_no_nulls_after_fill(self, sample_transactions):
        """Cards with 1 transaction should have stddev filled to 0."""
        result = add_aggregate_features(sample_transactions, groupby_col="card1")
        null_count = result.filter(F.col("card1_std_amt").isNull()).count()
        assert null_count == 0


class TestAddEmailFeatures:
    def test_adds_email_columns(self, sample_transactions):
        result = add_email_features(sample_transactions)
        for col in ("email_same_domain", "email_p_is_gmail"):
            assert col in result.columns

    def test_same_domain_is_binary(self, sample_transactions):
        result = add_email_features(sample_transactions)
        distinct = {row[0] for row in result.select("email_same_domain").distinct().collect()}
        assert distinct.issubset({0, 1})


class TestBuildMLPipeline:
    def test_pipeline_transforms_successfully(
        self, sample_transactions, sample_identity
    ):
        """End-to-end: preprocess → engineer → fit pipeline → transform."""
        # Preprocess
        clean = preprocess(sample_transactions, sample_identity)
        # Engineer features
        feature_df = engineer_features(
            clean,
            freq_encode_cols=["card1", "P_emaildomain"],
            agg_groupby_cols=["card1"],
        )
        # Build + fit pipeline
        pipeline = build_ml_pipeline()
        fitted = pipeline.fit(feature_df)
        transformed = fitted.transform(feature_df)

        assert "features" in transformed.columns

    def test_features_vector_non_empty(
        self, sample_transactions, sample_identity
    ):
        clean = preprocess(sample_transactions, sample_identity)
        feature_df = engineer_features(
            clean,
            freq_encode_cols=["card1"],
            agg_groupby_cols=["card1"],
        )
        pipeline = build_ml_pipeline()
        fitted = pipeline.fit(feature_df)
        transformed = fitted.transform(feature_df)

        # Check that at least one row has a non-empty features vector
        from pyspark.ml.linalg import DenseVector, SparseVector
        first_vec = transformed.select("features").first()["features"]
        assert first_vec is not None
        assert len(first_vec) > 0
