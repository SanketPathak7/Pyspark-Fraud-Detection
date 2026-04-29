"""
tests/test_etl.py – unit tests for ETL (ingest + preprocess).
"""

from __future__ import annotations

import pytest
from pyspark.sql import functions as F

from src.etl.preprocess import (
    binarise_m_columns,
    fill_numeric_nulls,
    fill_string_nulls,
    join_transaction_identity,
    normalise_transaction_amt,
    NULL_SENTINEL,
)


class TestBinariseMColumns:
    def test_maps_T_to_1(self, spark):
        df = spark.createDataFrame([("T",), ("F",), (None,)], ["M1"])
        result = binarise_m_columns(df, m_cols=["M1"])
        values = [row.M1 for row in result.collect()]
        assert values == [1, 0, -1]

    def test_null_becomes_minus_one(self, spark):
        df = spark.createDataFrame([(None,)], ["M1"])
        result = binarise_m_columns(df, m_cols=["M1"])
        assert result.collect()[0].M1 == -1

    def test_skips_missing_column(self, spark):
        """Should not raise if M-column not present in DataFrame."""
        df = spark.createDataFrame([(1,)], ["other_col"])
        result = binarise_m_columns(df, m_cols=["M1"])  # M1 absent
        assert "M1" not in result.columns


class TestFillNumericNulls:
    def test_fills_with_sentinel(self, spark):
        df = spark.createDataFrame([(None, 1.0), (2.0, None)], ["C1", "C2"])
        result = fill_numeric_nulls(df, sentinel=NULL_SENTINEL, extra_cols=["C1", "C2"])
        rows = result.collect()
        assert rows[0].C1 == NULL_SENTINEL
        assert rows[1].C2 == NULL_SENTINEL

    def test_non_null_unchanged(self, spark):
        df = spark.createDataFrame([(5.0,)], ["C1"])
        result = fill_numeric_nulls(df, extra_cols=["C1"])
        assert result.collect()[0].C1 == 5.0


class TestFillStringNulls:
    def test_fills_nulls(self, spark):
        df = spark.createDataFrame([(None,), ("visa",)], ["card4"])
        result = fill_string_nulls(df, fill_value="unknown")
        values = [row.card4 for row in result.collect()]
        assert "unknown" in values

    def test_existing_values_unchanged(self, spark):
        df = spark.createDataFrame([("visa",)], ["card4"])
        result = fill_string_nulls(df)
        assert result.collect()[0].card4 == "visa"


class TestNormaliseTransactionAmt:
    def test_adds_log_column(self, spark):
        df = spark.createDataFrame([(100.0,), (0.0,)], ["TransactionAmt"])
        result = normalise_transaction_amt(df)
        assert "TransactionAmt_log" in result.columns

    def test_log1p_zero_is_zero(self, spark):
        import math
        df = spark.createDataFrame([(0.0,)], ["TransactionAmt"])
        result = normalise_transaction_amt(df)
        assert result.collect()[0].TransactionAmt_log == pytest.approx(0.0)

    def test_positive_amount(self, spark):
        import math
        df = spark.createDataFrame([(99.0,)], ["TransactionAmt"])
        result = normalise_transaction_amt(df)
        assert result.collect()[0].TransactionAmt_log == pytest.approx(math.log1p(99.0))


class TestJoinTransactionIdentity:
    def test_left_join_preserves_all_transactions(
        self, sample_transactions, sample_identity
    ):
        joined = join_transaction_identity(sample_transactions, sample_identity)
        assert joined.count() == sample_transactions.count()

    def test_join_adds_identity_columns(
        self, sample_transactions, sample_identity
    ):
        joined = join_transaction_identity(sample_transactions, sample_identity)
        assert "DeviceType" in joined.columns
        assert "id_01" in joined.columns

    def test_unmatched_rows_have_null_identity(
        self, sample_transactions, sample_identity
    ):
        """Transactions without identity records should have null DeviceType."""
        joined = join_transaction_identity(sample_transactions, sample_identity)
        null_count = joined.filter(F.col("DeviceType").isNull()).count()
        # ~75 % of transactions have no identity → null_count should be > 0
        assert null_count > 0
