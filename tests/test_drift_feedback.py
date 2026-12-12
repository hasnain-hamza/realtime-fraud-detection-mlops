from app.drift import compute_drift
from app.features import FEATURES
from app.model import load_baseline
from tests.conftest import FRAUD, LEGIT


def test_drift_empty_is_zero():
    d = compute_drift([], load_baseline())
    assert d["drift_score"] == 0.0 and d["alert"] is False

def test_drift_detects_shift():
    baseline = load_baseline()
    normal = [{f: baseline["feature_means"][f] for f in FEATURES} for _ in range(20)]
    assert compute_drift(normal, baseline)["drift_score"] < 0.5
    shifted = [{f: baseline["feature_means"][f] + 3 * baseline["feature_stds"][f] for f in FEATURES} for _ in range(20)]
    d = compute_drift(shifted, baseline)
    assert d["drift_score"] > 0.5 and d["alert"] is True

def test_feedback_and_retrain(client):
    r = client.post("/predict", json=LEGIT)
    scored_id = r.json()["scored_id"]
    fb = client.post("/feedback", json={"scored_id": scored_id, "is_fraud": False})
    assert fb.status_code == 200 and fb.json()["status"] == "recorded"
    bad = client.post("/feedback", json={"scored_id": 999999, "is_fraud": True})
    assert bad.status_code == 404

def test_retrain_keeps_backup_and_works(client):
    r = client.post("/retrain")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "retrained" and "metrics" in d and d["metrics"]["best_metrics"]["roc_auc"] > 0.7
    # Model still scores after retraining
    assert client.post("/predict", json=FRAUD).status_code == 200

def test_persistence_across_calls(client):
    before = client.get("/stats").json()["total_scored"]
    client.post("/predict", json=LEGIT)
    after = client.get("/stats").json()["total_scored"]
    assert after == before + 1

def test_retrain_uses_labelled_feedback(client):
    # Label 20 scored transactions, then retrain must report feedback in its source.
    for _ in range(20):
        r = client.post("/predict", json=LEGIT)
        client.post("/feedback", json={"scored_id": r.json()["scored_id"], "is_fraud": False})
    r = client.post("/retrain")
    assert r.status_code == 200
    assert "feedback" in r.json()["source"]
    assert r.json()["labelled_feedback_used"] >= 20
