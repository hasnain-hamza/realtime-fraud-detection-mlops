import json

import pandas as pd

from app.data import make_transaction
from app.features import engineer_features
from app.model import (
    compute_metrics,
    explain_prediction,
    load_baseline,
    load_model,
    risk_band,
    train_model,
)


def test_train_produces_metrics():
    m = train_model(n=2000, seed=42)
    assert m["best_model"] in ("random_forest", "logistic_regression")
    assert m["best_metrics"]["roc_auc"] > 0.80
    assert m["best_metrics"]["precision"] > 0.30
    assert set(m["models"]) == {"random_forest", "logistic_regression"}

def test_train_saves_files(tmp_path=None):
    from app.config import METRICS_PATH, MODEL_PATH
    assert MODEL_PATH.exists() and METRICS_PATH.exists()
    assert json.loads(METRICS_PATH.read_text())["best_model"]

def test_load_model_predicts():
    model = load_model()
    X = engineer_features(pd.DataFrame([make_transaction()]))
    prob = model.predict_proba(X)[0]
    assert 0.0 <= prob[1] <= 1.0

def test_compute_metrics_perfect():
    m = compute_metrics([0, 0, 1, 1], [0.1, 0.2, 0.9, 0.8])
    assert m["precision"] == 1.0 and m["recall"] == 1.0 and m["roc_auc"] == 1.0

def test_risk_bands():
    assert risk_band(0.95) == "high" and risk_band(0.6) == "medium" and risk_band(0.3) == "low" and risk_band(0.05) == "minimal"

def test_explain_top_features():
    model = load_model()
    X = engineer_features(pd.DataFrame([make_transaction(amount=250000.0, merchant_category="crypto", hour=2)]))
    top = explain_prediction(model, X)
    assert len(top) == 3
    assert all("feature" in t and "contribution" in t for t in top)
    assert abs(sum(t["contribution"] for t in top) - 1.0) < 0.05 or sum(t["contribution"] for t in top) <= 1.0

def test_baseline_stats():
    b = load_baseline()
    assert "feature_means" in b and "feature_stds" in b and b["n"] > 0

def test_fraud_example_scores_higher_than_legit():
    model = load_model()
    legit = engineer_features(pd.DataFrame([make_transaction()]))
    fraud = engineer_features(pd.DataFrame([make_transaction(amount=250000.0, merchant_category="crypto", country="CN", home_country="PK", device="mobile", hour=2, velocity_1h=12, velocity_24h=45, avg_amount_30d=3000.0)]))
    assert float(model.predict_proba(fraud)[0][1]) > float(model.predict_proba(legit)[0][1])
