"""Training, persistence, prediction and explainability."""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import BASELINE_PATH, METRICS_PATH, MODEL_PATH, RANDOM_STATE
from .data import generate_transactions
from .features import FEATURES, engineer_features


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4) if len(set(y_true)) > 1 else 0.0,
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4) if len(set(y_true)) > 1 else 0.0,
        "threshold": threshold,
    }


def train_model(df: pd.DataFrame | None = None, n: int = 5000, seed: int = 42) -> dict:
    """Train RF + LogisticRegression, pick the better ROC-AUC, save model/metrics/baseline."""
    if df is None:
        df = generate_transactions(n=n, seed=seed)
    X = engineer_features(df)
    y = df["is_fraud"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    candidates = {
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1, class_weight="balanced_subsample"),
        "logistic_regression": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
    }
    results = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        prob = model.predict_proba(X_test)[:, 1]
        results[name] = {"model": model, "metrics": compute_metrics(y_test, prob)}
    best_name = max(results, key=lambda k: results[k]["metrics"]["roc_auc"])
    best = results[best_name]["model"]
    # Permutation importance on a test subsample (global explainability).
    sample = X_test.iloc[:500]
    try:
        perm = permutation_importance(best, sample, y_test.iloc[:500], n_repeats=5, random_state=RANDOM_STATE)
        importance = {f: round(float(v), 4) for f, v in zip(FEATURES, perm.importances_mean)}
    except (ValueError, TypeError, RuntimeError):
        importance = {f: 0.0 for f in FEATURES}
    metrics = {
        "best_model": best_name, "n_train": len(X_train), "n_test": len(X_test),
        "fraud_rate_train": round(float(y_train.mean()), 4), "fraud_rate_test": round(float(y_test.mean()), 4),
        "models": {k: v["metrics"] for k, v in results.items()}, "best_metrics": results[best_name]["metrics"],
        "feature_importance": dict(sorted(importance.items(), key=lambda kv: kv[1], reverse=True)),
    }
    baseline = {"feature_means": {f: float(X_train[f].mean()) for f in FEATURES}, "feature_stds": {f: float(X_train[f].std() or 1.0) for f in FEATURES}, "n": len(X_train)}
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    BASELINE_PATH.write_text(json.dumps(baseline, indent=2))
    load_model.cache_clear()
    load_metrics.cache_clear()
    load_baseline.cache_clear()
    return metrics


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        train_model()
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_metrics() -> dict:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return train_model()


@lru_cache(maxsize=1)
def load_baseline() -> dict:
    if BASELINE_PATH.exists():
        return json.loads(BASELINE_PATH.read_text())
    train_model()
    return json.loads(BASELINE_PATH.read_text())


def explain_prediction(model, features_df: pd.DataFrame, metrics: dict | None = None) -> list[dict]:
    """Top contributing features: global importance x standardised deviation from baseline."""
    baseline = load_baseline()
    importance = (metrics or load_metrics()).get("feature_importance", {})
    row = features_df.iloc[0]
    contribs = []
    for f in FEATURES:
        mean, std = baseline["feature_means"].get(f, 0.0), baseline["feature_stds"].get(f, 1.0)
        z = abs(float(row[f]) - mean) / (std or 1.0)
        contribs.append({"feature": f, "value": round(float(row[f]), 4), "contribution": round(float(importance.get(f, 0.0) * (1.0 + z)), 4)})
    contribs.sort(key=lambda d: d["contribution"], reverse=True)
    total = sum(c["contribution"] for c in contribs) or 1.0
    for c in contribs:
        c["contribution"] = round(c["contribution"] / total, 4)
    return contribs[:3]


def risk_band(prob: float, high: float = 0.80, fraud: float = 0.50) -> str:
    if prob >= high:
        return "high"
    if prob >= fraud:
        return "medium"
    if prob >= 0.20:
        return "low"
    return "minimal"
