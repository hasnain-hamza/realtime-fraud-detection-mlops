"""CLI: generate a deterministic synthetic dataset to CSV. Usage: python scripts/generate_data.py --n 5000 --seed 42 --out sample_data/transactions.csv"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.data import generate_transactions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="sample_data/transactions.csv")
    args = p.parse_args()
    df = generate_transactions(n=args.n, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows ({int(df['is_fraud'].sum())} fraud) to {out}")


if __name__ == "__main__":
    main()
