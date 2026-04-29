"""
scripts/generate_sample.py – synthetic IEEE-CIS-shaped data generator.

Generates ``train_transaction.csv`` and ``train_identity.csv`` under
``data/raw/`` so the full pipeline can be exercised without downloading
the Kaggle dataset.

Usage
─────
  python scripts/generate_sample.py --rows 50000 --fraud-rate 0.035
  python scripts/generate_sample.py --rows 590000   # full-scale local test

The schema mirrors the IEEE-CIS Fraud Detection Kaggle competition:
  https://www.kaggle.com/competitions/ieee-fraud-detection
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

SEED = 42
RNG = np.random.default_rng(SEED)

# ── Reference epoch helpers ───────────────────────────────────────────────────
# TransactionDT: seconds from 2017-11-30 spanning ~6 months
_DT_MIN = 86400          # 1 day in
_DT_MAX = 86400 * 180    # 6 months of data

PRODUCT_CDS = ["W", "H", "C", "S", "R"]
CARD4_VALUES = ["visa", "mastercard", "american express", "discover"]
CARD6_VALUES = ["credit", "debit"]
EMAIL_DOMAINS = [
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com",
    "anonymous.com", "protonmail.com", "icloud.com", "aol.com",
]
DEVICE_TYPES = ["desktop", "mobile", None]
DEVICE_INFOS = ["Windows", "MacOS", "iOS", "Android", "Linux", None]


def _choice(arr, size, p=None):
    return RNG.choice(arr, size=size, p=p)


def _float_or_nan(mu, sigma, size, nan_rate=0.1):
    vals = RNG.normal(mu, sigma, size).clip(0)
    mask = RNG.random(size) < nan_rate
    vals = vals.astype(float)
    vals[mask] = np.nan
    return vals


def generate_transactions(n: int, fraud_rate: float = 0.035) -> pd.DataFrame:
    """Generate a synthetic transaction table."""
    is_fraud = (RNG.random(n) < fraud_rate).astype(int)

    # Fraud transactions tend to have slightly higher amounts
    amounts = np.where(
        is_fraud,
        RNG.lognormal(5.0, 1.2, n),    # ~$150 median, higher variance
        RNG.lognormal(4.2, 1.0, n),    # ~$65 median
    ).clip(0.01)

    dt = RNG.integers(_DT_MIN, _DT_MAX, n)

    card1 = RNG.integers(1000, 18000, n)
    card2 = _float_or_nan(300, 100, n, nan_rate=0.05)
    card3 = _float_or_nan(150, 20, n, nan_rate=0.05)
    card4 = _choice(CARD4_VALUES, n, p=[0.45, 0.40, 0.09, 0.06])
    card5 = _float_or_nan(220, 10, n, nan_rate=0.05)
    card6 = _choice(CARD6_VALUES + [None], n, p=[0.45, 0.50, 0.05])

    addr1 = _float_or_nan(300, 100, n, nan_rate=0.20)
    addr2 = _float_or_nan(87, 10, n, nan_rate=0.20)
    dist1 = _float_or_nan(50, 40, n, nan_rate=0.60)
    dist2 = _float_or_nan(20, 15, n, nan_rate=0.90)

    p_email = _choice(EMAIL_DOMAINS + [None], n, p=[0.30, 0.18, 0.12, 0.08, 0.10, 0.05, 0.05, 0.05, 0.07])
    r_email = _choice(EMAIL_DOMAINS + [None], n, p=[0.28, 0.17, 0.11, 0.07, 0.12, 0.05, 0.05, 0.05, 0.10])

    data = {
        "TransactionID": np.arange(2987000, 2987000 + n),
        "isFraud": is_fraud,
        "TransactionDT": dt,
        "TransactionAmt": amounts.round(2),
        "ProductCD": _choice(PRODUCT_CDS, n, p=[0.56, 0.26, 0.07, 0.06, 0.05]),
        "card1": card1,
        "card2": card2.round(0),
        "card3": card3.round(0),
        "card4": card4,
        "card5": card5.round(0),
        "card6": card6,
        "addr1": addr1.round(0),
        "addr2": addr2.round(0),
        "dist1": dist1.round(0),
        "dist2": dist2.round(0),
        "P_emaildomain": p_email,
        "R_emaildomain": r_email,
    }

    # C1-C14 (count-based, mostly small integers)
    for i in range(1, 15):
        data[f"C{i}"] = _float_or_nan(2, 3, n, nan_rate=0.05).round(0)

    # D1-D15 (timedelta features)
    for i in range(1, 16):
        data[f"D{i}"] = _float_or_nan(100, 80, n, nan_rate=0.30).round(0)

    # M1-M9 (T/F flags)
    for i in range(1, 10):
        vals = _choice(["T", "F", None], n, p=[0.50, 0.40, 0.10])
        data[f"M{i}"] = vals

    # V1-V339 (engineered features; generate V1-V50 for sample)
    for i in range(1, 340):
        nan_rate = 0.05 if i <= 20 else 0.40 + min(0.50, i * 0.001)
        data[f"V{i}"] = _float_or_nan(0, 1, n, nan_rate=nan_rate).round(4)

    return pd.DataFrame(data)


def generate_identity(transaction_ids: np.ndarray, coverage: float = 0.25) -> pd.DataFrame:
    """
    Generate a synthetic identity table.

    Only ``coverage`` fraction of transactions have identity records,
    matching the ~25 % coverage in the real dataset.
    """
    n_id = int(len(transaction_ids) * coverage)
    ids = RNG.choice(transaction_ids, size=n_id, replace=False)

    data = {"TransactionID": ids}

    for i in range(1, 39):
        nan_rate = 0.3 + 0.01 * i
        vals = _float_or_nan(0, 10, n_id, nan_rate=nan_rate).round(1).astype(object)
        vals[np.isnan(vals.astype(float))] = None
        data[f"id_{i:02d}"] = vals

    data["DeviceType"] = _choice(DEVICE_TYPES, n_id, p=[0.50, 0.45, 0.05])
    data["DeviceInfo"] = _choice(DEVICE_INFOS, n_id, p=[0.35, 0.20, 0.15, 0.15, 0.10, 0.05])

    return pd.DataFrame(data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic IEEE-CIS-shaped data.")
    parser.add_argument("--rows", type=int, default=50_000,
                        help="Number of transaction rows (default: 50000)")
    parser.add_argument("--fraud-rate", type=float, default=0.035,
                        help="Fraction of fraudulent transactions (default: 0.035)")
    parser.add_argument("--output-dir", default="data/raw",
                        help="Output directory (default: data/raw)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Generating {args.rows:,} transactions (fraud rate: {args.fraud_rate:.1%}) …")
    tx = generate_transactions(args.rows, fraud_rate=args.fraud_rate)
    tx_path = os.path.join(args.output_dir, "train_transaction.csv")
    tx.to_csv(tx_path, index=False)
    fraud_count = tx["isFraud"].sum()
    print(f"  ✓ Transactions: {len(tx):,} rows  |  fraud: {fraud_count:,} ({fraud_count/len(tx):.2%})")
    print(f"  ✓ Saved: {tx_path}")

    print("Generating identity table …")
    identity = generate_identity(tx["TransactionID"].values)
    id_path = os.path.join(args.output_dir, "train_identity.csv")
    identity.to_csv(id_path, index=False)
    print(f"  ✓ Identity: {len(identity):,} rows")
    print(f"  ✓ Saved: {id_path}")

    print("\nDone. You can now run: make pipeline")


if __name__ == "__main__":
    main()
