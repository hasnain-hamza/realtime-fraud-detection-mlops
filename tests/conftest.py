import os
import sys
import tempfile
from pathlib import Path

import pytest

# Isolate all file state per test session BEFORE importing the app.
_tmp = Path(tempfile.mkdtemp(prefix="sentinel-test-"))
os.environ["MODEL_PATH"] = str(_tmp / "model.pkl")
os.environ["METRICS_PATH"] = str(_tmp / "metrics.json")
os.environ["BASELINE_PATH"] = str(_tmp / "baseline.json")
os.environ["DATABASE_PATH"] = str(_tmp / "sentinel.db")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from app.main import app

LEGIT = {"amount": 2500.0, "currency": "PKR", "merchant_category": "grocery", "country": "PK", "home_country": "PK", "device": "pos", "hour": 14, "velocity_1h": 1, "velocity_24h": 4, "avg_amount_30d": 3000.0}
FRAUD = {"amount": 250000.0, "currency": "PKR", "merchant_category": "crypto", "country": "CN", "home_country": "PK", "device": "mobile", "hour": 2, "velocity_1h": 12, "velocity_24h": 45, "avg_amount_30d": 3000.0}


@pytest.fixture(scope="session")
def client():
    return TestClient(app)
