# Contributing — Sentinel

1. Fork the repo, create a branch, and keep changes focused.
2. Add or update tests in `tests/` for any behaviour change.
3. Run `python -m pytest -q` and `ruff check app tests scripts` — both must pass.
4. Do not commit real transaction data, API keys, or credentials. All demo data
   must come from the seeded generator in `app/data.py`.
5. Keep the train/serve feature path identical: change features only in
   `app/features.py`, never in a separate serving copy.
