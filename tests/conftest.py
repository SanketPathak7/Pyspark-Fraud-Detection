"""
tests/conftest.py – shared PySpark fixtures.

SparkSession is created once per test session and reused.
Each test that needs fresh data receives a DataFrame fixture.
"""

from __future__ import annotations

import sys
import os
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from pyspark.sql import SparkSession


@pytest.fixture(scope="session")
def spark() -> SparkSession:
    """Minimal SparkSession for unit tests (local, no shuffle overhead)."""
    return (
        SparkSession.builder
        .master("local[2]")
        .appName("fraud-detection-tests")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.adaptive.enabled", "false")   # deterministic for tests
        .config("spark.ui.enabled", "false")
        .config("spark.driver.memory", "2g")
        .getOrCreate()
    )


@pytest.fixture(scope="function")
def sample_transactions(spark):
    """50-row synthetic transaction DataFrame."""
    from scripts.generate_sample import generate_transactions
    pdf = generate_transactions(n=200, fraud_rate=0.1)
    return spark.createDataFrame(pdf)


@pytest.fixture(scope="function")
def sample_identity(spark, sample_transactions):
    """Synthetic identity DataFrame covering ~25 % of sample_transactions."""
    from scripts.generate_sample import generate_identity
    import pandas as pd
    tx_ids = (
        sample_transactions
        .select("TransactionID")
        .toPandas()["TransactionID"]
        .values
    )
    pdf = generate_identity(tx_ids, coverage=0.25)
    return spark.createDataFrame(pdf)
