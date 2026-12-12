import pandas as pd
import pytest

from app.data import generate_transactions, make_transaction
from app.features import FEATURES, engineer_features


def test_generation_determinism():
    a = generate_transactions(n=200, seed=7)
    b = generate_transactions(n=200, seed=7)
    pd.testing.assert_frame_equal(a, b)

def test_generation_different_seed_differs():
    a = generate_transactions(n=200, seed=7)
    b = generate_transactions(n=200, seed=8)
    assert not a.equals(b)

def test_generation_shape_and_labels():
    df = generate_transactions(n=1000, seed=42)
    assert len(df) == 1000
    assert set(df["is_fraud"].unique()) <= {0, 1}
    assert 0.02 < df["is_fraud"].mean() < 0.30
    assert (df["amount"] > 0).all()
    assert df["hour"].between(0, 23).all()

def test_generation_columns():
    df = generate_transactions(n=10, seed=1)
    for c in ["amount", "merchant_category", "country", "device", "hour", "velocity_1h", "is_fraud"]:
        assert c in df.columns

def test_make_transaction_defaults_legit():
    t = make_transaction()
    assert t["merchant_category"] == "grocery" and t["country"] == "PK"

def test_make_transaction_overrides():
    t = make_transaction(amount=999.0, hour=3)
    assert t["amount"] == 999.0 and t["hour"] == 3

def test_engineer_features_columns():
    df = generate_transactions(n=50, seed=3)
    X = engineer_features(df)
    assert list(X.columns) == FEATURES
    assert len(X) == 50

def test_engineer_features_values():
    df = pd.DataFrame([make_transaction(amount=10000.0, avg_amount_30d=2500.0, hour=2, country="US", home_country="PK", merchant_category="crypto")])
    X = engineer_features(df)
    assert X.iloc[0]["is_night"] == 1
    assert X.iloc[0]["country_mismatch"] == 1
    assert X.iloc[0]["amount_vs_avg"] == pytest.approx(4.0)
    assert X.iloc[0]["merchant_risk"] == pytest.approx(0.90)

def test_engineer_features_no_nan():
    X = engineer_features(generate_transactions(n=200, seed=9))
    assert not X.isna().any().any()
