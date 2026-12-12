from tests.conftest import FRAUD, LEGIT


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"

def test_root_serves_dashboard(client):
    r = client.get("/")
    assert r.status_code == 200 and "Sentinel" in r.text

def test_predict_legit(client):
    r = client.post("/predict", json=LEGIT)
    assert r.status_code == 200
    d = r.json()
    assert d["label"] == "legit" and d["fraud_probability"] < 0.5
    assert d["risk_band"] in ("minimal", "low")
    assert len(d["top_features"]) == 3 and d["latency_ms"] >= 0

def test_predict_fraud(client):
    r = client.post("/predict", json=FRAUD)
    assert r.status_code == 200
    d = r.json()
    assert d["label"] == "fraud" and d["fraud_probability"] >= 0.5
    assert d["risk_band"] in ("medium", "high")

def test_predict_invalid_amount(client):
    bad = dict(LEGIT, amount=-5)
    assert client.post("/predict", json=bad).status_code == 422

def test_predict_invalid_currency(client):
    bad = dict(LEGIT, currency="XXX")
    assert client.post("/predict", json=bad).status_code == 422

def test_predict_invalid_hour(client):
    bad = dict(LEGIT, hour=25)
    assert client.post("/predict", json=bad).status_code == 422

def test_predict_invalid_merchant(client):
    bad = dict(LEGIT, merchant_category="spaceship")
    assert client.post("/predict", json=bad).status_code == 422

def test_predict_batch(client):
    r = client.post("/predict/batch", json={"transactions": [LEGIT, FRAUD]})
    assert r.status_code == 200 and r.json()["count"] == 2
    assert r.json()["results"][0]["label"] == "legit"

def test_predict_batch_empty_rejected(client):
    assert client.post("/predict/batch", json={"transactions": []}).status_code == 422

def test_metrics_endpoint(client):
    r = client.get("/metrics")
    assert r.status_code == 200 and "best_metrics" in r.json() and "roc_auc" in r.json()["best_metrics"]

def test_stats_endpoint(client):
    client.post("/predict", json=LEGIT)
    r = client.get("/stats")
    assert r.status_code == 200 and r.json()["total_scored"] >= 1

def test_drift_endpoint(client):
    r = client.get("/drift")
    assert r.status_code == 200
    assert "drift_score" in r.json() and "per_feature" in r.json() and "alert" in r.json()

def test_demo_transactions_endpoint(client):
    r = client.get("/demo-transactions")
    assert r.status_code == 200 and "legit" in r.json() and "fraud" in r.json()
