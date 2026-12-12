"""Configuration from environment variables (no secrets required)."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

FRAUD_THRESHOLD = float(os.environ.get("FRAUD_THRESHOLD", "0.50"))
HIGH_RISK_THRESHOLD = float(os.environ.get("HIGH_RISK_THRESHOLD", "0.80"))
MODEL_PATH = Path(os.environ.get("MODEL_PATH", str(BASE_DIR / "models" / "model.pkl")))
METRICS_PATH = Path(os.environ.get("METRICS_PATH", str(BASE_DIR / "models" / "metrics.json")))
BASELINE_PATH = Path(os.environ.get("BASELINE_PATH", str(BASE_DIR / "models" / "baseline.json")))
DATABASE_PATH = Path(os.environ.get("DATABASE_PATH", str(BASE_DIR / "data" / "sentinel.db")))
RANDOM_STATE = 42
