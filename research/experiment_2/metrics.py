"""Frozen Experiment 2 metrics. Primary = AUPRC."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def auprc(y, scores) -> float:
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    if y.min() == y.max():
        raise ValueError("AUPRC undefined: single class in y")
    return float(average_precision_score(y, scores))


def auroc(y, scores) -> float:
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    if y.min() == y.max():
        raise ValueError("AUROC undefined: single class in y")
    return float(roc_auc_score(y, scores))


def prevalence(y) -> float:
    y = np.asarray(y)
    return float(y.mean())


def lift(auprc_value: float, pi: float) -> float:
    if pi <= 0:
        raise ValueError("lift undefined when prevalence <= 0")
    return float(auprc_value / pi)


def operating_points(y, scores, rates=(0.001, 0.005, 0.01, 0.02, 0.05)) -> dict:
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    n = len(y)
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y[order]
    out = {}
    n_pos = int(y.sum())
    for r in rates:
        k = max(1, int(np.floor(r * n)))
        reviewed = y_sorted[:k]
        tp = int(reviewed.sum())
        out[str(r)] = {
            "k": k,
            "precision": float(tp / k) if k else None,
            "recall": float(tp / n_pos) if n_pos else None,
        }
    return out


def summarize_scores(y, scores) -> dict:
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    pi = prevalence(y)
    ap = auprc(y, scores)
    return {
        "n": int(len(y)),
        "n_positive": int(y.sum()),
        "n_negative": int((1 - y).sum()),
        "prevalence": pi,
        "auprc": ap,
        "lift": lift(ap, pi),
        "auroc": auroc(y, scores),
        "operating_points": operating_points(y, scores),
    }
