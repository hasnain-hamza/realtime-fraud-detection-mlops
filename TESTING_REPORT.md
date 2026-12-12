# Testing Report — Sentinel

**Date verified:** 2026-12-12 (local, Python 3.12.3)
**Command:** `python -m pytest -q` in a clean venv from `requirements-dev.txt`

## Results
- **pytest: 37 passed, 0 failed** (20.4 s; 1 harmless Starlette/httpx deprecation warning from FastAPI's TestClient)
- **Ruff: all checks passed** (`ruff check app tests scripts`)
- **Secret scan:** `grep -riE "api[_-]?key|password|token|secret" --include="*.py" app scripts tests` plus a manual review found no API keys, tokens, or hardcoded passwords. The only matches are the words "API" in docs/comments and the `X-API-Key`-free design (no auth header exists).

## Coverage (37 tests)
- Data generation: determinism (same seed → identical frame), different seed differs, shape/labels/columns, `make_transaction` defaults/overrides.
- Features: exact feature list, night/mismatch/amount-ratio values, no NaNs.
- Model: training produces metrics (ROC-AUC > 0.80 asserted), files saved, `load_model` predicts, perfect-case metrics, risk bands, top-3 explanations, baseline stats, fraud example scores higher than legit.
- API: health, dashboard HTML, predict legit/fraud, invalid amount/currency/hour/merchant (422), batch + empty batch rejection, metrics, stats, drift, demo-transactions.
- Drift/feedback/retraining: empty drift = 0, 3-std shift detected with alert, feedback recorded + unknown id 404, retrain keeps backup and still scores, retrain with 20 labelled feedback rows reports `feedback` in its source, persistence across calls (stats count +1).

## Live server verification (real Uvicorn, port 8001, fresh DB)
- `/health`: `{"status": "ok", "model_loaded": true}`
- Legit transaction → `legit`, probability **0.115**, risk `minimal` (first request 454.61 ms — includes model load; second request 93.08 ms)
- Fraud example → `fraud`, probability **0.71**, risk `medium`
- Invalid amount → **422**; batch of 2 → count 2; dashboard `/` → **200**
- Drift with only 2 extreme examples scored: **1.4598, alert True** (expected — the sample was 2 extremes, not representative traffic)
- `scripts/demo.py` (20 transactions, seed 123): **TP=1 FP=0 TN=19 FN=0, precision 1.000, recall 1.000**
- Drift after demo traffic: **0.2343, alert False**; stats: total 24 scored, 3 flagged, fraud rate 0.125
- Feedback recorded; `/retrain` → 200, new metrics identical to the seeded run (ROC-AUC 0.8910); predict after retrain still flags fraud.

## Training metrics (5,000 rows, 441 fraud, 80/20 split)
- Random Forest (selected): precision 0.8947, recall 0.7727, F1 0.8293, ROC-AUC 0.8910, PR-AUC 0.7855
- Logistic Regression: precision 0.8434, recall 0.7955, F1 0.8187, ROC-AUC 0.8559, PR-AUC 0.7355
- Top permutation importance: `velocity_24h` 0.0984 — all other features ≈ 0. The model leans heavily on transaction velocity; see Limitations.

## Bugs fixed during development
1. **Ruff: 19 findings** — unsorted imports, unused imports (`Path`, `generate_transactions`, `load_metrics`, `BASELINE_PATH`, `METRICS_PATH`), blind `except Exception` → narrowed to `(ValueError, TypeError, RuntimeError)`, unnecessary `int()` casts. Fixed with `ruff check --fix` + one manual edit; final run clean.
2. **Model reload on every prediction** — `load_model()` re-read the 9.2 MB pickle per request (250–550 ms). Added `lru_cache` on model/metrics/baseline loaders, cleared on retrain. Latency fell to ~93 ms on the second request.
3. **Server verification failed at first** — `httpx` in the verify script honoured proxy env vars and refused localhost. Fixed with `trust_env=False` (the same fix the earlier RAG project needed). `scripts/demo.py` already uses `trust_env=False`.
4. **Retrain did not actually use feedback** — first version only counted labelled rows. Fixed: scored rows now store the full raw transaction (`raw_json`), and retrain rebuilds those rows and trains on synthetic + feedback data (tested with 20 labels).

## Known limitations (honest)
- **Synthetic data only.** No real bank data. The generator's fraud pattern is simple, so the model leans on `velocity_24h`; real fraud is subtler and would need real labelled data, calibration, and fairness/bias checks.
- **Latency is ~90 ms, not <10 ms.** A 200-tree Random Forest + per-request explainability is not a production-grade scorer; a smaller model, ONNX, or batching would be needed for true millisecond SLAs, and the model should be loaded once at startup rather than lazily on first request.
- **Drift is mean-shift, not full PSI.** It detects large shifts (verified with a 3-std shift) but not subtle distribution changes; quantile-binned PSI is a next step.
- **No authentication.** Endpoints are open by design for a local portfolio demo; do not expose this service publicly without adding auth.
- **Feedback needs ≥ 20 labels** before it is used in retraining; below that, retraining is synthetic-only.
- **Docker image was not built in this environment** (no Docker daemon here); Dockerfile/compose use the verified install/run commands, but `docker compose up --build` has not been run.
- **No live LLM** — none is used or needed; explanations are feature-based, not generated text.
