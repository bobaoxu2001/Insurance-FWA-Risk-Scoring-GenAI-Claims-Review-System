"""Frozen M0–M6 definitions. Hyperparameters are not tunable after lock."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from features import F0, F1, F2

RANDOM_SEED = 42
C_GRID = [0.01, 0.1, 1.0, 10.0]

MODEL_SPEC = {
    "M0": {"name": "trivial_prevalence", "fit": False, "features": []},
    "M1": {
        "name": "Tot_Mdcr_Pymt_Amt_ranker",
        "fit": False,
        "features": ["Tot_Mdcr_Pymt_Amt"],
        "orientation": "higher_equals_higher_risk",
    },
    "M2": {"name": "volume_family_logistic", "class": "M6", "features": list(F0)},
    "M3": {"name": "safe_non_volume_logistic", "class": "M6", "features": list(F1)},
    "M4": {"name": "leak_free_combined_logistic", "class": "M6", "features": list(F2)},
    "M5": {
        "name": "rf_experiment_0_1_class",
        "class": "RandomForestClassifier",
        "features": list(F2),
        "n_estimators": 200,
        "max_depth": 12,
        "class_weight": "balanced",
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
        "criterion": "gini",
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "bootstrap": True,
        "calibration": "none",
    },
    "M6": {
        "name": "l2_logistic",
        "class": "LogisticRegression",
        "features": list(F2),
        "penalty": "l2",
        "class_weight": "balanced",
        "max_iter": 1000,
        "solver": "lbfgs",
        "random_state": RANDOM_SEED,
        "fit_intercept": True,
        "C_grid": list(C_GRID),
        "calibration": "none",
    },
}


def make_logistic(C: float) -> LogisticRegression:
    return LogisticRegression(
        penalty="l2",
        class_weight="balanced",
        max_iter=1000,
        solver="lbfgs",
        random_state=RANDOM_SEED,
        fit_intercept=True,
        C=float(C),
    )


def make_rf() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1,
        criterion="gini",
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        bootstrap=True,
    )


def m0_scores(n: int, prevalence: float) -> np.ndarray:
    return np.full(n, float(prevalence), dtype=np.float64)


def m1_scores(frame) -> np.ndarray:
    return np.asarray(frame["Tot_Mdcr_Pymt_Amt"], dtype=np.float64)
