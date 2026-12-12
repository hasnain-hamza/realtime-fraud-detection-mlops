"""Streaming demo: score 20 synthetic transactions via the live API and report precision/recall.

Usage (server running on 127.0.0.1:8000): python scripts/demo.py [--base-url http://127.0.0.1:8000]
"""
import argparse
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.data import generate_transactions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = p.parse_args()
    df = generate_transactions(n=20, seed=123)
    tp = fp = tn = fn = 0
    with httpx.Client(base_url=args.base_url, timeout=10, trust_env=False) as client:
        health = client.get("/health").json()
        print(f"Server: {health}")
        for _, row in df.iterrows():
            payload = {
                "amount": float(row["amount"]), "currency": "PKR", "merchant_category": row["merchant_category"],
                "country": row["country"], "home_country": row["home_country"], "device": row["device"],
                "hour": int(row["hour"]), "velocity_1h": int(row["velocity_1h"]),
                "velocity_24h": int(row["velocity_24h"]), "avg_amount_30d": float(row["avg_amount_30d"]),
            }
            r = client.post("/predict", json=payload)
            pred = 1 if r.json()["label"] == "fraud" else 0
            true = int(row["is_fraud"])
            if pred == 1 and true == 1:
                tp += 1
            elif pred == 1 and true == 0:
                fp += 1
            elif pred == 0 and true == 0:
                tn += 1
            else:
                fn += 1
            print(f"{row['transaction_id']} true={true} pred={pred} prob={r.json()['fraud_probability']:.3f}")
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    print(f"Demo results: TP={tp} FP={fp} TN={tn} FN={fn} precision={precision:.3f} recall={recall:.3f} (n=20, seed=123)")


if __name__ == "__main__":
    main()
