# API Documentation — Sentinel

Base URL: `http://127.0.0.1:8000`. Interactive docs: `/docs`.

## `GET /health`
Returns `{"status": "ok", "service": "sentinel", "version": "1.0.0", "model_loaded": true}`.

## `POST /predict`
Score one transaction. Body (all fields required except `transaction_id`):

```json
{"amount": 2500.0, "currency": "PKR", "merchant_category": "grocery",
 "country": "PK", "home_country": "PK", "device": "pos", "hour": 14,
 "velocity_1h": 1, "velocity_24h": 4, "avg_amount_30d": 3000.0}
```

Validation: `amount > 0` and ≤ 10,000,000; `currency` in PKR/USD/EUR/GBP/AED;
`merchant_category` in grocery/electronics/travel/fashion/fuel/online_marketplace/restaurant/crypto;
`device` in mobile/desktop/pos; `hour` 0–23; velocities ≥ 0. Invalid input → **422**.

Response:
```json
{"scored_id": 1, "fraud_probability": 0.115, "label": "legit", "risk_band": "minimal",
 "top_features": [{"feature": "velocity_24h", "value": 4.0, "contribution": 0.9747}],
 "latency_ms": 93.08}
```
Labels: probability ≥ 0.50 → `fraud`, else `legit`. Risk bands: ≥ 0.80 high,
≥ 0.50 medium, ≥ 0.20 low, else minimal.

## `POST /predict/batch`
Body: `{"transactions": [...]}` (1–100). Returns `{"count": n, "results": [...]}`.

## `GET /metrics`
Training metrics for both models, the selected model, and permutation feature importance.

## `GET /stats`
`{total_scored, flagged_fraud, fraud_rate, avg_probability, recent: [...]}` (last 20).

## `GET /drift`
`{drift_score, alert, n_recent, per_feature: {...}}`. Alert when overall > 0.50
or any feature > 1.0. Empty history → drift 0.0, no alert.

## `POST /feedback`
Body: `{"scored_id": 1, "is_fraud": false}`. Records the analyst label.
Unknown id → **404**.

## `POST /retrain`
Backs up the current model to `models/model_backup.pkl`, retrains, clears the
model cache, and returns `{status, source, labelled_feedback_used, backup, metrics}`.
If ≥ 20 labelled feedback rows exist, their stored raw transactions are
rebuilt into training rows and combined with 3,000 fresh synthetic rows; the
source is reported as `synthetic+N_feedback_rows`. With fewer than 20 labels
it retrains on fresh synthetic data only.

## `GET /demo-transactions`
One clearly legit and one clearly fraudulent example transaction.
