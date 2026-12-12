"""FastAPI service: scoring, batch, drift, feedback, retraining, stats."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import (
    FRAUD_THRESHOLD,
    HIGH_RISK_THRESHOLD,
    MODEL_PATH,
)
from .data import generate_transactions, make_transaction
from .db import get_conn, insert_scored, labelled_feedback, recent_scored, set_feedback
from .db import stats as db_stats
from .drift import compute_drift
from .features import FEATURES, engineer_features
from .model import (
    explain_prediction,
    load_baseline,
    load_metrics,
    load_model,
    risk_band,
    train_model,
)
from .models import BatchIn, FeedbackIn, PredictionOut, TransactionIn

app = FastAPI(title="Sentinel — Real-Time Fraud Detection", version=__version__,
              description="Scores transactions in milliseconds, explains flags, and monitors model drift.")
STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _score_one(txn: TransactionIn, conn) -> PredictionOut:
    start = time.perf_counter()
    model = load_model()
    metrics = load_metrics()
    df = pd.DataFrame([txn.model_dump()])
    feats = engineer_features(df)
    prob = float(model.predict_proba(feats)[0][1])
    label = "fraud" if prob >= FRAUD_THRESHOLD else "legit"
    band = risk_band(prob, HIGH_RISK_THRESHOLD, FRAUD_THRESHOLD)
    top = explain_prediction(model, feats, metrics)
    scored_id = insert_scored(conn, txn.model_dump(), {f: float(feats.iloc[0][f]) for f in FEATURES}, prob, label, band)
    latency = round((time.perf_counter() - start) * 1000, 2)
    return PredictionOut(scored_id=scored_id, fraud_probability=round(prob, 4), label=label, risk_band=band, top_features=top, latency_ms=latency)


@app.get("/health")
def health():
    return {"status": "ok", "service": "sentinel", "version": __version__, "model_loaded": MODEL_PATH.exists()}


@app.get("/")
def index():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {"service": "sentinel", "docs": "/docs"}


@app.post("/predict", response_model=PredictionOut)
def predict(txn: TransactionIn):
    with get_conn() as conn:
        return _score_one(txn, conn)


@app.post("/predict/batch")
def predict_batch(payload: BatchIn):
    results = []
    with get_conn() as conn:
        for txn in payload.transactions:
            results.append(_score_one(txn, conn).model_dump())
    return {"count": len(results), "results": results}


@app.get("/metrics")
def metrics():
    return load_metrics()


@app.get("/stats")
def stats():
    with get_conn() as conn:
        s = db_stats(conn)
        recent = recent_scored(conn, limit=20)
    return {**s, "recent": recent}


@app.get("/drift")
def drift(limit: int = 200):
    with get_conn() as conn:
        rows = recent_scored(conn, limit=limit)
    feats = [json.loads(r["features_json"]) for r in rows if r.get("features_json")]
    return compute_drift(feats, load_baseline())


@app.post("/feedback")
def feedback(payload: FeedbackIn):
    with get_conn() as conn:
        ok = set_feedback(conn, payload.scored_id, 1 if payload.is_fraud else 0)
    if not ok:
        raise HTTPException(status_code=404, detail="scored transaction not found")
    return {"status": "recorded", "scored_id": payload.scored_id, "is_fraud": payload.is_fraud}


@app.post("/retrain")
def retrain():
    """Retrain on labelled feedback if available, otherwise on fresh synthetic data.

    The previous model is kept as models/model_backup.pkl before replacement.
    """
    with get_conn() as conn:
        labelled = labelled_feedback(conn)
    df = None
    source = "synthetic"
    if len(labelled) >= 20:
        # Rebuild real training rows from feedback: each labelled row stores
        # its full raw transaction, so it can be retrained on directly.
        fb_rows = []
        for row in labelled:
            if not row.get("raw_json"):
                continue
            raw = json.loads(row["raw_json"])
            raw["is_fraud"] = int(row["feedback_label"])
            fb_rows.append(raw)
        if fb_rows:
            fb_df = pd.DataFrame(fb_rows)
            df = pd.concat([generate_transactions(n=3000, seed=43), fb_df], ignore_index=True)
            source = f"synthetic+{len(fb_rows)}_feedback_rows"
    if MODEL_PATH.exists():
        shutil.copy2(MODEL_PATH, MODEL_PATH.parent / "model_backup.pkl")
    metrics = train_model(df=df)
    return {"status": "retrained", "source": source, "labelled_feedback_used": len(labelled), "backup": "models/model_backup.pkl", "metrics": metrics}


@app.get("/demo-transactions")
def demo_transactions():
    """Two hand-crafted examples: one clearly legit, one clearly fraudulent."""
    legit = make_transaction()
    fraud = make_transaction(amount=250000.0, merchant_category="crypto", country="CN", home_country="PK", device="mobile", hour=2, velocity_1h=12, velocity_24h=45, avg_amount_30d=3000.0)
    return {"legit": legit, "fraud": fraud}
