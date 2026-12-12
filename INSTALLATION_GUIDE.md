# Installation Guide — Sentinel

## Requirements
- Python 3.11+ (tested on 3.12.3)
- pip; optional: Docker + docker-compose

## Local install
```bash
git clone <repo-url> realtime-fraud-detection-mlops
cd realtime-fraud-detection-mlops
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/train.py          # optional — the server auto-trains on first run
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000 (dashboard) and http://127.0.0.1:8000/docs (API docs).

## Docker
```bash
docker compose up --build
# http://127.0.0.1:8000 — the image trains the model at build time
```

## Generate data / run the demo
```bash
python scripts/generate_data.py --n 5000 --seed 42 --out sample_data/transactions.csv
python scripts/demo.py           # needs the server running; scores 20 transactions
```

## Tests
```bash
pip install -r requirements-dev.txt
python -m pytest -q
ruff check app tests scripts
```

## Configuration
Copy `.env.example` to `.env` if you want to change thresholds/paths
(`FRAUD_THRESHOLD`, `HIGH_RISK_THRESHOLD`, `MODEL_PATH`, `DATABASE_PATH`).
No secrets are needed — nothing in this project calls an external API.
