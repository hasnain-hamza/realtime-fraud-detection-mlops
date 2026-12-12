"""Feature engineering — the same code path is used for training and serving."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import COUNTRY_RISK, DEVICE_RISK, MERCHANT_RISK

FEATURES = [
    "log_amount", "amount_vs_avg", "hour", "is_night", "is_weekend_hour",
    "merchant_risk", "country_mismatch", "country_risk", "device_risk",
    "velocity_1h", "velocity_24h",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw transaction rows into the numeric feature matrix."""
    df = df.copy()
    df["log_amount"] = np.log1p(df["amount"].clip(lower=0))
    df["amount_vs_avg"] = (df["amount"] / df["avg_amount_30d"].clip(lower=1.0)).clip(upper=50.0)
    df["is_night"] = ((df["hour"] < 5) | (df["hour"] >= 23)).astype(int)
    df["is_weekend_hour"] = ((df["hour"] >= 20) | (df["hour"] <= 2)).astype(int)
    df["merchant_risk"] = df["merchant_category"].map(MERCHANT_RISK).fillna(0.3)
    df["country_mismatch"] = (df["country"] != df["home_country"]).astype(int)
    df["country_risk"] = df["country"].map(COUNTRY_RISK).fillna(0.3)
    df["device_risk"] = df["device"].map(DEVICE_RISK).fillna(0.3)
    return df[FEATURES].astype(float)
