# Sentinel — Real-Time Fraud Detection & ML Monitoring Platform

> Banks need to score a transaction in milliseconds, explain **why** it was flagged,
> and know **when the model drifts** — not just train a model once in a notebook.
> Sentinel does all three, offline, with no API keys and no paid services.

## What it does

- **Scores transactions live** (`POST /predict`): fraud probability, label, risk band,
  top contributing features, and latency in ms.
- **Explains every flag**: top-3 contributing features per prediction, plus global
  permutation importance from training.
- **Watches for drift** (`GET /drift`): compares recently scored transactions against
  the training baseline (mean-shift per feature) and raises an alert.
- **Learns from feedback** (`POST /feedback` + `POST /retrain`): analysts label scored
  transactions; retraining keeps the old model as `models/model_backup.pkl`.
- **Dashboard** at `/`: score a transaction, load a fraud example, see live stats,
  drift, and recent decisions.

## Results (verified, 2026-12-12)

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| **Random Forest (selected)** | **0.8947** | 0.7727 | **0.8293** | **0.8910** | **0.7855** |
| Logistic Regression | 0.8434 | 0.7955 | 0.8187 | 0.8559 | 0.7355 |

- **Tests: 37 passed, 0 failed** (`python -m pytest -q`); **Ruff: all checks passed**.
- Live demo (`scripts/demo.py`, 20 synthetic transactions, seed 123):
  **precision 1.000, recall 1.000** (TP=1, FP=0, TN=19, FN=0).
- Live server: legit transaction → `legit`, probability 0.115; fraud example →
  `fraud`, probability 0.71. Drift after realistic demo traffic: 0.2343, no alert.

## Architecture

```mermaid
flowchart LR
    Client[Dashboard / API client] --> API[FastAPI service]
    API --> FE[Feature engineering]
    FE --> Model[RandomForest model]
    Model --> Explain[Explainability]
    API --> DB[(SQLite: scored txns + feedback)]
    DB --> Drift[Drift monitor]
    Drift --> API
    DB --> Retrain[Retraining pipeline]
    Retrain --> Model
```

```
scripts/generate_data.py  →  sample_data/transactions.csv   (seeded synthetic data)
scripts/train.py          →  models/model.pkl, metrics.json, baseline.json
app/main.py (FastAPI)     →  /predict, /predict/batch, /drift, /feedback, /retrain, /stats, /metrics
app/static/index.html     →  dashboard served at /
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/train.py          # trains and saves the model (also auto-trains on first run)
uvicorn app.main:app --reload    # open http://127.0.0.1:8000
python scripts/demo.py           # scores 20 transactions via the live API
```

Docker:

```bash
docker compose up --build   # http://127.0.0.1:8000
```

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service + model status |
| GET | `/` | Dashboard |
| POST | `/predict` | Score one transaction |
| POST | `/predict/batch` | Score up to 100 transactions |
| GET | `/metrics` | Training metrics + feature importance |
| GET | `/stats` | Scoring counts + recent decisions |
| GET | `/drift` | Drift score, per-feature drift, alert flag |
| POST | `/feedback` | Label a scored transaction (fraud / not fraud) |
| POST | `/retrain` | Retrain; keeps old model as backup |
| GET | `/demo-transactions` | One legit + one fraud example |

Full details: [API_DOCUMENTATION.md](API_DOCUMENTATION.md).
Architecture: [PROJECT_ARCHITECTURE.md](PROJECT_ARCHITECTURE.md).
Install: [INSTALLATION_GUIDE.md](INSTALLATION_GUIDE.md).
Tests: [TESTING_REPORT.md](TESTING_REPORT.md).

## Data — honest note

All data is **synthetic and seeded** (deterministic generator in `app/data.py`):
5,000 rows, 441 fraud (8.8%). No real bank data, no customer data, no API keys.
That makes the project reproducible, but a model trained on synthetic data must
**not** be used to block real payments without training on real, labelled data
and proper validation. See [TESTING_REPORT.md](TESTING_REPORT.md) for limitations.

## Screenshots

> Dashboard screenshots to be added after first run — the dashboard is served at
> `http://127.0.0.1:8000` and shows the scoring form, live stats, drift, and recent decisions.
