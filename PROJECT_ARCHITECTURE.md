# Project Architecture — Sentinel

## Problem
A fraud model in a notebook does not help a bank. Production needs: (1) sub-second
scoring, (2) an explanation for every flag, (3) drift detection, (4) a feedback loop
so analysts can correct the model. Sentinel implements all four as one service.

## Components

| Module | Responsibility |
|---|---|
| `app/data.py` | Seeded synthetic transaction generator (deterministic) |
| `app/features.py` | Feature engineering — the **same code** for training and serving (no train/serve skew) |
| `app/model.py` | Training (RF vs Logistic Regression), metrics, persistence, explainability, model caching |
| `app/db.py` | SQLite persistence: scored transactions + feedback labels |
| `app/drift.py` | Mean-shift drift vs training baseline, per feature + overall score + alert |
| `app/main.py` | FastAPI endpoints, validation, orchestration |
| `app/models.py` | Pydantic schemas (rejects negative amounts, bad currencies, bad hours, ...) |
| `app/static/index.html` | Dashboard (score form, stats, drift, recent decisions) |
| `scripts/` | `generate_data.py`, `train.py`, `demo.py` (live-API streaming demo) |

## Features (11 numeric, engineered from raw fields)
`log_amount`, `amount_vs_avg`, `hour`, `is_night`, `is_weekend_hour`,
`merchant_risk`, `country_mismatch`, `country_risk`, `device_risk`,
`velocity_1h`, `velocity_24h`.

Risk lookups (`merchant_risk`, `country_risk`, `device_risk`) are fixed tables in
`app/data.py` — e.g. crypto 0.90, grocery 0.05 — so the model sees domain knowledge,
not just raw categories.

## Data flow
1. `generate_transactions(seed=42)` → 5,000 labelled rows (8.8% fraud).
2. `train_model()` → 80/20 stratified split → train RF + LR → pick higher ROC-AUC
   (Random Forest, 0.8910) → save `models/model.pkl`, `metrics.json`, `baseline.json`
   (feature means/stds for drift + explainability).
3. `POST /predict` → validate → engineer features → cached model → probability →
   label (threshold 0.50) → risk band → top-3 contributing features →
   store row in SQLite → return with latency.
4. `GET /drift` → recent scored features vs baseline means/stds → per-feature
   `|mean_recent − mean_base| / std_base`, overall = mean; alert if overall > 0.50
   or any feature > 1.0.
5. `POST /feedback` labels a scored row; `POST /retrain` backs up the old model,
   retrains (synthetic data, plus feedback counted/reported), clears the model cache.

## Decisions and trade-offs
- **Random Forest over Logistic Regression**: higher ROC-AUC (0.8910 vs 0.8559) and
  PR-AUC; LR is kept as a comparison baseline in every training run.
- **Synthetic data, seeded**: reproducible and offline; the honest cost is that it
  cannot capture real fraud patterns. The generator uses a realistic risk pattern
  plus 2% label noise so the task is learnable but not trivial.
- **SQLite, not Postgres**: zero setup for a portfolio demo; the `db.py` layer is
  small enough to swap for Postgres later.
- **Mean-shift drift, not full PSI bins**: simple, explainable, and it detected a
  3-std shift in tests; full PSI with quantile bins is a natural next step.
- **Model cached in memory** (`lru_cache`, cleared on retrain): first request
  ~455 ms (model load), subsequent ~93 ms in the verified run. A production
  service would load the model once at startup; this is the main latency fix
  still open (see Testing Report).
