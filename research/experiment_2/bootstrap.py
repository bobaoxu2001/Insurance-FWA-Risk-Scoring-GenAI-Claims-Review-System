"""Provider-level stratified percentile bootstrap. Seed 42."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _safe_metrics(y, scores):
    if y.min() == y.max():
        return None
    return (
        float(average_precision_score(y, scores)),
        float(roc_auc_score(y, scores)),
    )


def stratified_bootstrap(y, scores, n_boot=1000, seed=42) -> dict:
    """Resample scored NPIs, preserving class counts when both classes exist.

    Single-class replicates are recorded and skipped (cannot occur under
    stratified resampling unless a class has size 0 in the original sample).
    """
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    rng = np.random.RandomState(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    auprcs = []
    aurocs = []
    lifts = []
    skipped = 0
    n_pos = len(pos)
    n_neg = len(neg)
    if n_pos == 0 or n_neg == 0:
        return {
            "n_boot_requested": n_boot,
            "n_boot_used": 0,
            "n_skipped_single_class": n_boot,
            "auprc_ci": [None, None],
            "auroc_ci": [None, None],
            "lift_ci": [None, None],
            "note": "original sample has a single class; bootstrap undefined",
        }
    pi_base = n_pos / (n_pos + n_neg)
    for _ in range(n_boot):
        idx = np.concatenate(
            [
                rng.choice(pos, size=n_pos, replace=True),
                rng.choice(neg, size=n_neg, replace=True),
            ]
        )
        yb = y[idx]
        sb = scores[idx]
        mets = _safe_metrics(yb, sb)
        if mets is None:
            skipped += 1
            continue
        ap, au = mets
        auprcs.append(ap)
        aurocs.append(au)
        lifts.append(ap / pi_base)
    auprcs = np.asarray(auprcs)
    aurocs = np.asarray(aurocs)
    lifts = np.asarray(lifts)
    return {
        "n_boot_requested": n_boot,
        "n_boot_used": int(len(auprcs)),
        "n_skipped_single_class": int(skipped),
        "auprc_ci": [float(np.percentile(auprcs, 2.5)), float(np.percentile(auprcs, 97.5))],
        "auroc_ci": [float(np.percentile(aurocs, 2.5)), float(np.percentile(aurocs, 97.5))],
        "lift_ci": [float(np.percentile(lifts, 2.5)), float(np.percentile(lifts, 97.5))],
        "seed": seed,
        "unit": "npi_year_row",
        "stratified": True,
    }


def ci95(arr) -> list:
    arr = np.asarray(arr, dtype=float)
    return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]
