"""Drift monitoring: mean-shift / PSI-style comparison vs the training baseline."""
from __future__ import annotations

import numpy as np

from .features import FEATURES


def compute_drift(recent_features: list[dict], baseline: dict) -> dict:
    """Return overall drift score, per-feature drift and an alert flag.

    Per-feature drift = |recent mean - baseline mean| / baseline std (capped at 5).
    Overall = mean across features. Alert when overall > 0.50 or any feature > 1.0.
    Empty recent data returns zero drift (nothing to compare yet).
    """
    if not recent_features:
        return {"drift_score": 0.0, "alert": False, "n_recent": 0, "per_feature": {f: 0.0 for f in FEATURES}}
    per_feature = {}
    for f in FEATURES:
        vals = [float(r[f]) for r in recent_features if f in r]
        if not vals:
            per_feature[f] = 0.0
            continue
        mean, std = baseline["feature_means"].get(f, 0.0), baseline["feature_stds"].get(f, 1.0) or 1.0
        per_feature[f] = round(float(min(abs(float(np.mean(vals)) - mean) / std, 5.0)), 4)
    score = round(float(np.mean(list(per_feature.values()))), 4)
    alert = bool(score > 0.50 or max(per_feature.values()) > 1.0)
    return {"drift_score": score, "alert": alert, "n_recent": len(recent_features), "per_feature": per_feature}
