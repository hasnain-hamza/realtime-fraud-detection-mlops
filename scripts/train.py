"""CLI: train the model and print metrics. Usage: python scripts/train.py [--n 5000]"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.model import train_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=5000)
    args = p.parse_args()
    print(json.dumps(train_model(n=args.n), indent=2))


if __name__ == "__main__":
    main()
