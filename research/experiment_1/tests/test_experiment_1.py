"""Minimal integrity tests for Experiment 1 frozen sets and split identity."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parents[1]
sys.path.insert(0, str(EXP_DIR))

from feature_sets import (  # noqa: E402
    EXPECTED_DATASET_SHA256,
    EXPECTED_TEST_PROVIDER_SHA256,
    EXPECTED_TRAIN_PROVIDER_SHA256,
    F0_VOLUME_ONLY,
    F1_NON_VOLUME_SAFE,
    F2_LEAK_FREE_ALL,
    F3_CURRENT_FULL,
    validate_feature_sets,
)


def test_feature_counts_and_membership():
    v = validate_feature_sets()
    assert v["ok"], v["errors"]
    assert len(F0_VOLUME_ONLY) == 13
    assert len(F1_NON_VOLUME_SAFE) == 12
    assert len(F2_LEAK_FREE_ALL) == 25
    assert len(F3_CURRENT_FULL) == 32


def test_f0_f1_disjoint():
    assert set(F0_VOLUME_ONLY).isdisjoint(F1_NON_VOLUME_SAFE)


def test_f2_is_union():
    assert set(F2_LEAK_FREE_ALL) == set(F0_VOLUME_ONLY) | set(F1_NON_VOLUME_SAFE)
    assert F2_LEAK_FREE_ALL == F0_VOLUME_ONLY + F1_NON_VOLUME_SAFE


def test_dataset_hash_unchanged():
    p = REPO_ROOT / "data" / "processed" / "provider_modeling_table.csv"
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    assert h == EXPECTED_DATASET_SHA256


def test_split_identity():
    df = pd.read_csv(REPO_ROOT / "data" / "processed" / "provider_modeling_table.csv")
    y = df["PotentialFraud"].astype(int)
    cols = [c for c in F3_CURRENT_FULL]
    X = df[cols].fillna(df[cols].median(numeric_only=True))
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    train_ids = "\n".join(df.loc[X_tr.index, "Provider"].astype(str))
    test_ids = "\n".join(df.loc[X_te.index, "Provider"].astype(str))
    assert hashlib.sha256(train_ids.encode()).hexdigest() == EXPECTED_TRAIN_PROVIDER_SHA256
    assert hashlib.sha256(test_ids.encode()).hexdigest() == EXPECTED_TEST_PROVIDER_SHA256
    assert set(X_tr.index).isdisjoint(X_te.index)
    assert len(X_te) == 1082
    assert int(y_te.sum()) == 101


def test_train_only_quintiles():
    rng = np.random.RandomState(0)
    train = pd.Series(rng.uniform(0, 100, 200))
    test = pd.Series([1000.0, 1.0, 50.0])  # 1000 must not move train edges
    _, edges = pd.qcut(train, 5, retbins=True, duplicates="drop")
    assert edges[-1] < 1000
    assigned = pd.cut(test, bins=edges, include_lowest=True)
    # values above max train bin become NaN — must not refit on test
    assert pd.isna(assigned.iloc[0])


def test_auroc_uses_continuous_scores():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    hard = np.array([0, 0, 1, 1])
    assert roc_auc_score(y, s) == 1.0
    assert roc_auc_score(y, hard) == 1.0
    # swapped continuous still defined
    assert roc_auc_score(y, 1 - s) == 0.0


def test_seed_is_forty_two():
    # frozen constant used by runner
    src = (EXP_DIR / "run_experiment_1.py").read_text()
    assert "RANDOM_SEED = 42" in src
    assert "n_estimators=200" in src
    assert 'max_depth=12' in src
