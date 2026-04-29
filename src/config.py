"""
src/config.py – typed configuration loader.

Reads conf/pipeline.yaml and exposes a singleton Config object.
Environment-variable overrides follow the pattern:
    FRAUD_<SECTION>_<KEY>=value
e.g.  FRAUD_SPARK_DRIVER_MEMORY=8g
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import yaml


ROOT = Path(__file__).parent.parent
CONF_PATH = ROOT / "conf" / "pipeline.yaml"


def _load_yaml() -> dict:
    with open(CONF_PATH, "r") as f:
        return yaml.safe_load(f)


def _env(section: str, key: str, default):
    """Return env-var override or default."""
    env_key = f"FRAUD_{section.upper()}_{key.upper()}"
    val = os.environ.get(env_key)
    if val is None:
        return default
    # basic type coercion
    if isinstance(default, bool):
        return val.lower() in ("1", "true", "yes")
    if isinstance(default, int):
        return int(val)
    if isinstance(default, float):
        return float(val)
    return val


@dataclass
class SparkConfig:
    app_name: str
    master: str
    driver_memory: str
    executor_memory: str
    shuffle_partitions: int
    broadcast_threshold_mb: int
    advisory_partition_size_mb: int
    log_level: str

    @classmethod
    def from_dict(cls, d: dict) -> "SparkConfig":
        return cls(
            app_name=_env("spark", "app_name", d["app_name"]),
            master=_env("spark", "master", d["master"]),
            driver_memory=_env("spark", "driver_memory", d["driver_memory"]),
            executor_memory=_env("spark", "executor_memory", d["executor_memory"]),
            shuffle_partitions=_env("spark", "shuffle_partitions", d["shuffle_partitions"]),
            broadcast_threshold_mb=_env("spark", "broadcast_threshold_mb", d["broadcast_threshold_mb"]),
            advisory_partition_size_mb=_env("spark", "advisory_partition_size_mb", d["advisory_partition_size_mb"]),
            log_level=_env("spark", "log_level", d["log_level"]),
        )


@dataclass
class PathConfig:
    raw_dir: Path
    processed_dir: Path
    features_dir: Path
    models_dir: Path
    reports_dir: Path
    transaction_file: str
    identity_file: str

    @property
    def transaction_csv(self) -> str:
        return str(self.raw_dir / self.transaction_file)

    @property
    def identity_csv(self) -> str:
        return str(self.raw_dir / self.identity_file)

    @property
    def processed_transactions(self) -> str:
        return str(self.processed_dir / "transactions")

    @property
    def feature_store(self) -> str:
        return str(self.features_dir / "feature_store")

    @classmethod
    def from_dict(cls, d: dict) -> "PathConfig":
        base = ROOT
        return cls(
            raw_dir=base / d["raw_dir"],
            processed_dir=base / d["processed_dir"],
            features_dir=base / d["features_dir"],
            models_dir=base / d["models_dir"],
            reports_dir=base / d["reports_dir"],
            transaction_file=d["transaction_file"],
            identity_file=d["identity_file"],
        )


@dataclass
class ETLConfig:
    transaction_partition_col: str
    transaction_num_partitions: int
    null_sentinel: int
    write_format: str
    write_mode: str

    @classmethod
    def from_dict(cls, d: dict) -> "ETLConfig":
        return cls(**d)


@dataclass
class FeatureConfig:
    freq_encode_cols: List[str]
    agg_groupby_cols: List[str]
    m_cols: List[str]
    categorical_cols: List[str]
    tx_dt_reference: str

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureConfig":
        return cls(**d)


@dataclass
class XGBConfig:
    max_depth: int
    n_estimators: int
    learning_rate: float
    subsample: float
    colsample_bytree: float
    min_child_weight: int
    gamma: float
    eval_metric: str
    early_stopping_rounds: int
    num_workers: int
    use_gpu: bool


@dataclass
class ModelConfig:
    label_col: str
    features_col: str
    prediction_col: str
    probability_col: str
    test_size: float
    random_seed: int
    xgb: XGBConfig

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        xgb_d = d.pop("xgb")
        return cls(xgb=XGBConfig(**xgb_d), **d)


@dataclass
class MLflowConfig:
    experiment_name: str
    tracking_uri: str
    log_models: bool
    log_datasets: bool

    @classmethod
    def from_dict(cls, d: dict) -> "MLflowConfig":
        return cls(**d)


@dataclass
class Config:
    spark: SparkConfig
    paths: PathConfig
    etl: ETLConfig
    features: FeatureConfig
    model: ModelConfig
    mlflow: MLflowConfig

    @classmethod
    def load(cls, path: Path = CONF_PATH) -> "Config":
        raw = _load_yaml()
        return cls(
            spark=SparkConfig.from_dict(raw["spark"]),
            paths=PathConfig.from_dict(raw["paths"]),
            etl=ETLConfig.from_dict(raw["etl"]),
            features=FeatureConfig.from_dict(raw["features"]),
            model=ModelConfig.from_dict(raw["model"]),
            mlflow=MLflowConfig.from_dict(raw["mlflow"]),
        )


# Singleton – import and reuse across modules
cfg = Config.load()
