"""Deterministic synthetic transaction generator.

Everything is seeded: the same seed always produces the same dataset.
Fraud is generated from a realistic risk pattern (high amount, night hours,
country mismatch, high velocity, risky merchant) plus noise, so no single
feature perfectly separates the classes — like real fraud data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MERCHANT_CATEGORIES = ["grocery", "electronics", "travel", "fashion", "fuel", "online_marketplace", "restaurant", "crypto"]
COUNTRIES = ["PK", "US", "GB", "AE", "DE", "IN", "SA", "CN"]
DEVICES = ["mobile", "desktop", "pos"]
CURRENCIES = ["PKR", "USD", "EUR", "GBP", "AED"]

MERCHANT_RISK = {
    "grocery": 0.05, "restaurant": 0.10, "fuel": 0.10, "fashion": 0.25,
    "travel": 0.35, "electronics": 0.45, "online_marketplace": 0.55, "crypto": 0.90,
}
DEVICE_RISK = {"pos": 0.05, "desktop": 0.20, "mobile": 0.30}
COUNTRY_RISK = {"PK": 0.10, "US": 0.15, "GB": 0.15, "AE": 0.20, "DE": 0.15, "IN": 0.25, "SA": 0.25, "CN": 0.40}


def generate_transactions(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate n synthetic labelled transactions deterministically."""
    rng = np.random.default_rng(seed)
    is_fraud_latent = rng.random(n) < 0.08
    rows = []
    for i in range(n):
        fraud = bool(is_fraud_latent[i])
        merchant = str(rng.choice(MERCHANT_CATEGORIES, p=[0.25, 0.10, 0.08, 0.12, 0.10, 0.15, 0.12, 0.08])) if not fraud else str(rng.choice(MERCHANT_CATEGORIES, p=[0.05, 0.20, 0.10, 0.10, 0.02, 0.23, 0.05, 0.25]))
        home_country = str(rng.choice(COUNTRIES))
        country = home_country if (not fraud and rng.random() < 0.92) or (fraud and rng.random() < 0.45) else str(rng.choice(COUNTRIES))
        device = str(rng.choice(DEVICES)) if not fraud else str(rng.choice(DEVICES, p=[0.55, 0.35, 0.10]))
        hour = int(rng.integers(0, 24)) if not fraud else int(rng.choice([0, 1, 2, 3, 4, 22, 23, 12, 15], p=[0.18, 0.15, 0.12, 0.10, 0.08, 0.15, 0.12, 0.05, 0.05]))
        amount = float(rng.lognormal(mean=7.5, sigma=0.9)) if not fraud else float(rng.lognormal(mean=9.2, sigma=1.0))
        velocity_1h = int(rng.poisson(1.2)) if not fraud else int(rng.poisson(6.0))
        velocity_24h = int(rng.poisson(5.0)) if not fraud else int(rng.poisson(22.0))
        avg_amount_30d = float(rng.lognormal(mean=7.3, sigma=0.8))
        # Label: fraud pattern + noise (5% label noise) so the task is learnable but not trivial.
        score = (
            0.25 * (amount > 50000) + 0.20 * (country != home_country) + 0.20 * (hour in (0, 1, 2, 3, 4))
            + 0.20 * (velocity_1h >= 4) + 0.15 * MERCHANT_RISK[merchant] + 0.10 * (device == "mobile")
        )
        label = 1 if (fraud and rng.random() < 0.92) or (not fraud and score >= 0.85 and rng.random() < 0.30) else 0
        if rng.random() < 0.02:
            label = 1 - label
        rows.append({
            "transaction_id": f"txn_{seed}_{i:06d}", "amount": round(amount, 2),
            "currency": "PKR", "merchant_category": merchant, "country": country,
            "home_country": home_country, "device": device, "hour": hour,
            "velocity_1h": velocity_1h, "velocity_24h": velocity_24h,
            "avg_amount_30d": round(avg_amount_30d, 2), "is_fraud": label,
        })
    return pd.DataFrame(rows)


def make_transaction(**overrides):
    """One hand-crafted transaction dict (defaults = clearly legitimate)."""
    txn = {
        "amount": 2500.0, "currency": "PKR", "merchant_category": "grocery",
        "country": "PK", "home_country": "PK", "device": "pos", "hour": 14,
        "velocity_1h": 1, "velocity_24h": 4, "avg_amount_30d": 3000.0,
    }
    txn.update(overrides)
    return txn
