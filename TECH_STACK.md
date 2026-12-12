# Tech Stack — Sentinel

| Layer | Technology | Why |
|---|---|---|
| Language | Python 3.12 | Team standard; scikit-learn ecosystem |
| API | FastAPI + Uvicorn | Async-ready, automatic OpenAPI docs at `/docs`, Pydantic validation |
| ML | scikit-learn (RandomForest, LogisticRegression), NumPy, pandas | No GPU/API needed; deterministic, testable |
| Explainability | scikit-learn permutation importance + importance × deviation contributions | No extra dependency; every prediction gets top-3 reasons |
| Storage | SQLite (stdlib) | Zero-setup persistence for scored transactions + feedback |
| Frontend | Static HTML/JS served by FastAPI | No build step; dashboard works from the same service |
| Containers | Docker + docker-compose | Reproducible deployment; trains the model at image build |
| CI | GitHub Actions | `ruff check` + `pytest -q` on every push/PR |
| Testing | pytest (36 tests), Ruff | Determinism, endpoints, drift, feedback, retraining, persistence |

## No paid services, no API keys
Everything runs offline. Configuration is only thresholds and file paths
(`.env.example`): `FRAUD_THRESHOLD=0.50`, `HIGH_RISK_THRESHOLD=0.80`.

## Requirements
- `requirements.txt`: fastapi, uvicorn, pydantic, scikit-learn, numpy, pandas, joblib, httpx
- `requirements-dev.txt`: + pytest, ruff
