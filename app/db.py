"""SQLite persistence for scored transactions and feedback labels."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .config import DATABASE_PATH


def get_conn(path: Path | None = None) -> sqlite3.Connection:
    path = path or DATABASE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE IF NOT EXISTS scored_transactions (
        id INTEGER PRIMARY KEY AUTOINCREMENT, transaction_id TEXT, timestamp TEXT DEFAULT (datetime('now')),
        amount REAL, merchant_category TEXT, country TEXT, device TEXT, hour INTEGER,
        features_json TEXT, raw_json TEXT, fraud_probability REAL, label TEXT, risk_band TEXT,
        true_label INTEGER, feedback_label INTEGER)""")
    # Backfill for databases created before raw_json existed.
    cols = [r[1] for r in conn.execute("PRAGMA table_info(scored_transactions)")]
    if "raw_json" not in cols:
        conn.execute("ALTER TABLE scored_transactions ADD COLUMN raw_json TEXT")
    conn.commit()
    conn.commit()
    return conn


def insert_scored(conn, txn: dict, features: dict, prob: float, label: str, band: str) -> int:
    cur = conn.execute(
        "INSERT INTO scored_transactions (transaction_id, amount, merchant_category, country, device, hour, features_json, raw_json, fraud_probability, label, risk_band) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (txn.get("transaction_id"), txn["amount"], txn["merchant_category"], txn["country"], txn["device"], int(txn["hour"]), json.dumps(features), json.dumps(txn), float(prob), label, band))
    conn.commit()
    return int(cur.lastrowid)


def set_feedback(conn, scored_id: int, is_fraud: int) -> bool:
    cur = conn.execute("UPDATE scored_transactions SET feedback_label=? WHERE id=?", (int(is_fraud), scored_id))
    conn.commit()
    return cur.rowcount > 0


def recent_scored(conn, limit: int = 50) -> list[dict]:
    rows = conn.execute("SELECT * FROM scored_transactions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def labelled_feedback(conn) -> list[dict]:
    rows = conn.execute("SELECT * FROM scored_transactions WHERE feedback_label IS NOT NULL").fetchall()
    return [dict(r) for r in rows]


def stats(conn) -> dict:
    total = conn.execute("SELECT COUNT(*) c FROM scored_transactions").fetchone()["c"]
    flagged = conn.execute("SELECT COUNT(*) c FROM scored_transactions WHERE label='fraud'").fetchone()["c"]
    avg = conn.execute("SELECT AVG(fraud_probability) a FROM scored_transactions").fetchone()["a"]
    return {"total_scored": int(total), "flagged_fraud": int(flagged), "fraud_rate": round(float(flagged / total), 4) if total else 0.0, "avg_probability": round(float(avg or 0.0), 4)}
