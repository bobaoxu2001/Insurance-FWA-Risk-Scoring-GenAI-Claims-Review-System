#!/usr/bin/env python3
"""
Experiment 0 — official-split RF vs predeclared total_reimbursed ranker.

Reproduces src/modeling.py random-split Random Forest exactly, then compares
it to a single-column ranking score. Isolated research code; does not edit
production sources or datasets.

Run from repository root:

    python research/experiment_0/run_experiment_0.py
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXP_DIR / "results"
MANIFEST_DIR = EXP_DIR / "manifests"
TABLE_PATH = REPO_ROOT / "data" / "processed" / "provider_modeling_table.csv"
METRICS_PATH = REPO_ROOT / "outputs" / "reports" / "model_metrics.json"

RAW_FILES = [
    REPO_ROOT / "data" / "raw" / "Train-1542865627584.csv",
    REPO_ROOT / "data" / "raw" / "Train_Beneficiarydata-1542865627584.csv",
    REPO_ROOT / "data" / "raw" / "Train_Inpatientdata-1542865627584.csv",
    REPO_ROOT / "data" / "raw" / "Train_Outpatientdata-1542865627584.csv",
]

# Logic copied from src/modeling.py (do not import production modules).
ID_LIKE_COLS = [
    "claim_id", "policyholder_id", "provider_id", "claim_date",
    "service_type", "diagnosis_group", "state",
    "Provider", "median_claim_date",
]
EXCLUDE_FROM_MODEL = ["rule_based_risk_score"]
TARGET_COLS = ["PotentialFraud", "fraud_label"]

# Frozen protocol
RANDOM_SEED = 42
TEST_SIZE = 0.2
N_BOOTSTRAP = 1000
HISTORICAL_RF_AUROC = 0.9526
REPRO_ABORT_TOL = 0.010
H1_REL = 0.95
H1_ABS = 0.030
H1_FAIL_DELTA = 0.050
H1_FAIL_REL = 0.90

# Historical claims (not used as the reproduction target except 0.9526)
HISTORICAL_CLAIMS = {
    "outputs/reports/model_metrics.json": 0.9526,
    "README.md headline / table": 0.9526,
    "outputs/reports/executive_summary.md": 0.9535,
    "resume_bullets.md": 0.9535,
}


def sha256_file(path: Path) -> dict:
    if not path.exists():
        return {"path": str(path.relative_to(REPO_ROOT)), "exists": False}
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return {
        "path": str(path.relative_to(REPO_ROOT)),
        "exists": True,
        "sha256": h.hexdigest(),
        "bytes": path.stat().st_size,
    }


def git_capture() -> dict:
    def _run(args):
        try:
            return subprocess.check_output(args, cwd=REPO_ROOT, text=True).strip()
        except Exception as exc:  # noqa: BLE001
            return f"<unavailable: {exc}>"

    return {
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "head": _run(["git", "rev-parse", "HEAD"]),
        "status": _run(["git", "status", "--short"]),
        "log_1": _run(["git", "log", "-1", "--oneline"]),
    }


def detect_target(df: pd.DataFrame) -> str:
    for t in TARGET_COLS:
        if t in df.columns:
            return t
    raise ValueError(f"No target column found. Tried {TARGET_COLS}. Got {list(df.columns)}")


def get_model_features(df: pd.DataFrame, target: str) -> list[str]:
    drop = ID_LIKE_COLS + [target] + EXCLUDE_FROM_MODEL
    return [
        c for c in df.columns
        if c not in drop and pd.api.types.is_numeric_dtype(df[c])
    ]


def hash_id_list(ids) -> str:
    payload = "\n".join(map(str, ids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def decide_h1(delta: float, recovery: float) -> str:
    if recovery >= H1_REL or delta <= H1_ABS:
        return "PASS"
    if delta > H1_FAIL_DELTA and recovery < H1_FAIL_REL:
        return "FAIL"
    return "BORDERLINE"


def stratified_paired_bootstrap(y, score_a, score_b, n_boot, seed):
    """Resample test rows jointly, preserving class counts. Returns AUCs and deltas."""
    y = np.asarray(y)
    score_a = np.asarray(score_a, dtype=float)
    score_b = np.asarray(score_b, dtype=float)
    rng = np.random.RandomState(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    auc_a = np.empty(n_boot)
    auc_b = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos, size=len(pos), replace=True),
            rng.choice(neg, size=len(neg), replace=True),
        ])
        auc_a[i] = roc_auc_score(y[idx], score_a[idx])
        auc_b[i] = roc_auc_score(y[idx], score_b[idx])
    delta = auc_a - auc_b
    return auc_a, auc_b, delta


def percentile_ci(arr, lo=2.5, hi=97.5):
    return float(np.percentile(arr, lo)), float(np.percentile(arr, hi))


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    started = datetime.now(timezone.utc).isoformat()
    git = git_capture()

    data_manifest = {
        "captured_at_utc": started,
        "modeling_table": sha256_file(TABLE_PATH),
        "historical_metrics_json": sha256_file(METRICS_PATH),
        "raw_files": [sha256_file(p) for p in RAW_FILES],
        "source_files": [
            sha256_file(REPO_ROOT / "src" / "modeling.py"),
            sha256_file(REPO_ROOT / "config.py"),
        ],
    }
    (MANIFEST_DIR / "data_manifest.json").write_text(
        json.dumps(data_manifest, indent=2) + "\n"
    )

    run_manifest = {
        "experiment": "experiment_0",
        "started_at_utc": started,
        "git": git,
        "python": {
            "executable": sys.executable,
            "version": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": __import__("sklearn").__version__,
        },
        "frozen": {
            "dataset": str(TABLE_PATH.relative_to(REPO_ROOT)),
            "target_candidates": TARGET_COLS,
            "split": {
                "method": "sklearn.model_selection.train_test_split",
                "test_size": TEST_SIZE,
                "random_state": RANDOM_SEED,
                "stratify": True,
            },
            "rf": {
                "class": "RandomForestClassifier",
                "n_estimators": 200,
                "max_depth": 12,
                "class_weight": "balanced",
                "random_state": RANDOM_SEED,
                "n_jobs": -1,
            },
            "volume_ranker": "total_reimbursed",
            "volume_orientation": "higher_reimbursement_is_higher_risk",
            "orientation_source": (
                "docs/RELIABILITY_AUDIT_RESEARCH_PROTOCOL.md §7 B1: "
                "Score = total_reimbursed (higher = more positive). "
                "Not chosen by inspecting test AUROC."
            ),
            "primary_metric": "AUROC",
            "n_bootstrap": N_BOOTSTRAP,
            "bootstrap": "stratified paired, unit=test provider row, seed=42",
            "historical_rf_auroc_primary": HISTORICAL_RF_AUROC,
            "reproduction_abort_tolerance": REPRO_ABORT_TOL,
        },
    }

    if not TABLE_PATH.exists():
        raise FileNotFoundError(TABLE_PATH)

    df = pd.read_csv(TABLE_PATH)
    target = detect_target(df)
    if target != "PotentialFraud":
        run_manifest["target_warning"] = (
            f"Detected target {target!r}, not PotentialFraud. Stopping."
        )
        (MANIFEST_DIR / "run_manifest.json").write_text(
            json.dumps(run_manifest, indent=2) + "\n"
        )
        print("PROTOCOL / IMPLEMENTATION TARGET MISMATCH:", target)
        return 2

    y_raw = df[target]
    if set(pd.unique(y_raw)) - {0, 1}:
        raise ValueError(f"Unexpected label values: {sorted(pd.unique(y_raw))}")
    y = y_raw.astype(int)

    feature_cols = get_model_features(df, target)
    if "total_reimbursed" not in feature_cols:
        raise RuntimeError("total_reimbursed missing from numeric feature set")

    # Existing leaky imputation: full-table median BEFORE split (src/modeling.py).
    X = df[feature_cols].fillna(df[feature_cols].median(numeric_only=True)).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    train_ids = df.loc[X_train.index, "Provider"].astype(str).tolist()
    test_ids = df.loc[X_test.index, "Provider"].astype(str).tolist()
    split_record = {
        "n_total": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "train_positive": int(y_train.sum()),
        "train_negative": int((y_train == 0).sum()),
        "test_positive": int(y_test.sum()),
        "test_negative": int((y_test == 0).sum()),
        "train_prevalence": float(y_train.mean()),
        "test_prevalence": float(y_test.mean()),
        "stratified": True,
        "seed": RANDOM_SEED,
        "test_size": TEST_SIZE,
        "train_provider_id_sha256": hash_id_list(train_ids),
        "test_provider_id_sha256": hash_id_list(test_ids),
        "train_index_sha256": hash_id_list(sorted(map(int, X_train.index.tolist()))),
        "test_index_sha256": hash_id_list(sorted(map(int, X_test.index.tolist()))),
        "feature_cols": feature_cols,
        "n_features": len(feature_cols),
    }

    # --- Phase 3: reproduce RF ---
    rf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        max_depth=12,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    rf_scores = rf.predict_proba(X_test)[:, 1]
    rf_auroc = float(roc_auc_score(y_test, rf_scores))
    repro_diff = abs(rf_auroc - HISTORICAL_RF_AUROC)
    rf_reproduced = repro_diff <= REPRO_ABORT_TOL

    historical_diffs = {
        name: abs(rf_auroc - val) for name, val in HISTORICAL_CLAIMS.items()
    }

    if not rf_reproduced:
        payload = {
            "status": "EXPERIMENT_0_INVALID",
            "reason": "RF_BASELINE_NOT_REPRODUCIBLE",
            "rf_auroc_reproduced": rf_auroc,
            "historical_rf_auroc": HISTORICAL_RF_AUROC,
            "reproduction_difference": repro_diff,
            "tolerance": REPRO_ABORT_TOL,
            "split": split_record,
            "historical_diffs": historical_diffs,
        }
        (RESULTS_DIR / "experiment_0_results.json").write_text(
            json.dumps(payload, indent=2) + "\n"
        )
        run_manifest["status"] = "INVALID"
        run_manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        (MANIFEST_DIR / "run_manifest.json").write_text(
            json.dumps(run_manifest, indent=2) + "\n"
        )
        print("EXPERIMENT_0_INVALID — RF BASELINE NOT REPRODUCIBLE")
        print(f"  reproduced={rf_auroc:.6f} historical={HISTORICAL_RF_AUROC:.4f} "
              f"abs_diff={repro_diff:.6f} tol={REPRO_ABORT_TOL}")
        return 3

    print(f"RF_AUROC_REPRODUCED {rf_auroc:.6f}  |historical {HISTORICAL_RF_AUROC:.4f}|  "
          f"abs_diff={repro_diff:.6f}")

    # --- Phase 4: volume ranker (orientation frozen BEFORE scoring) ---
    volume_orientation = {
        "column": "total_reimbursed",
        "higher_means": "higher_predicted_risk",
        "decided_from": "frozen protocol B1, not from test-label performance",
        "transform": "none",
        "fitted_model": False,
    }
    print("VOLUME_ORIENTATION_LOCKED:", json.dumps(volume_orientation))

    volume_raw = df.loc[X_test.index, "total_reimbursed"]
    volume_scores = volume_raw.to_numpy(dtype=float)
    if np.isnan(volume_scores).any():
        raise RuntimeError("NaNs in test total_reimbursed; would corrupt AUROC")
    if not np.array_equal(volume_scores, X_test["total_reimbursed"].to_numpy(dtype=float)):
        raise RuntimeError("Raw total_reimbursed does not match imputed test column")

    volume_auroc = float(roc_auc_score(y_test, volume_scores))
    delta = rf_auroc - volume_auroc
    recovery = volume_auroc / rf_auroc
    h1 = decide_h1(delta, recovery)
    gate_a = h1  # PASS / BORDERLINE / FAIL

    # --- Phase 6: paired stratified bootstrap ---
    auc_rf_b, auc_vol_b, delta_b = stratified_paired_bootstrap(
        y_test.to_numpy(), rf_scores, volume_scores, N_BOOTSTRAP, RANDOM_SEED
    )
    rf_ci = percentile_ci(auc_rf_b)
    vol_ci = percentile_ci(auc_vol_b)
    delta_ci = percentile_ci(delta_b)
    bootstrap_summary = {
        "n_bootstrap": N_BOOTSTRAP,
        "seed": RANDOM_SEED,
        "method": "stratified_paired_resample_of_test_rows",
        "unit": "provider (test row)",
        "rf_auroc_mean": float(auc_rf_b.mean()),
        "volume_auroc_mean": float(auc_vol_b.mean()),
        "delta_mean": float(delta_b.mean()),
        "rf_auroc_ci95": {"low": rf_ci[0], "high": rf_ci[1]},
        "volume_auroc_ci95": {"low": vol_ci[0], "high": vol_ci[1]},
        "paired_delta_ci95": {"low": delta_ci[0], "high": delta_ci[1]},
        "note": "Bootstrap CIs do not redefine H1. H1 uses frozen point estimates.",
    }
    (RESULTS_DIR / "bootstrap_summary.json").write_text(
        json.dumps(bootstrap_summary, indent=2) + "\n"
    )

    # --- Phase 7: sanity checks ---
    train_set = set(X_train.index)
    test_set = set(X_test.index)
    sanity = {
        "no_nan_rf_scores": bool(not np.isnan(rf_scores).any()),
        "no_nan_volume_scores": bool(not np.isnan(volume_scores).any()),
        "scores_aligned_to_same_test_rows": bool(len(rf_scores) == len(volume_scores) == len(y_test)),
        "target_is_PotentialFraud": target == "PotentialFraud",
        "positive_class_is_1": bool(set(np.unique(y_test)) <= {0, 1} and int(y_test.max()) == 1),
        "train_test_index_overlap": int(len(train_set & test_set)),
        "volume_not_standardized": True,
        "volume_is_raw_ranker_not_fitted_model": True,
        "rf_uses_predict_proba_not_hard_labels": True,
        "rf_n_features_in": int(rf.n_features_in_),
        "rf_n_features_expected": len(feature_cols),
        "imputation_is_full_table_median_before_split": True,
        "total_reimbursed_in_rf_feature_set": "total_reimbursed" in feature_cols,
    }
    sanity["all_passed"] = (
        sanity["no_nan_rf_scores"]
        and sanity["no_nan_volume_scores"]
        and sanity["scores_aligned_to_same_test_rows"]
        and sanity["target_is_PotentialFraud"]
        and sanity["positive_class_is_1"]
        and sanity["train_test_index_overlap"] == 0
        and sanity["rf_n_features_in"] == sanity["rf_n_features_expected"]
    )

    results = {
        "status": "COMPLETE",
        "experiment": "experiment_0",
        "gate_a": f"GATE_A_{gate_a}",
        "h1": h1,
        "dataset": str(TABLE_PATH.relative_to(REPO_ROOT)),
        "target": target,
        "split": "80/20 stratified random, sklearn train_test_split, seed 42",
        "seed": RANDOM_SEED,
        "rf_auroc": round(rf_auroc, 6),
        "volume_auroc": round(volume_auroc, 6),
        "delta_rf_minus_volume": round(delta, 6),
        "recovery_ratio": round(recovery, 6),
        "rf_auroc_full_precision": rf_auroc,
        "volume_auroc_full_precision": volume_auroc,
        "delta_full_precision": delta,
        "recovery_full_precision": recovery,
        "rf_95ci": [rf_ci[0], rf_ci[1]],
        "volume_95ci": [vol_ci[0], vol_ci[1]],
        "paired_delta_95ci": [delta_ci[0], delta_ci[1]],
        "historical_rf_auroc_primary": HISTORICAL_RF_AUROC,
        "reproduction_difference": repro_diff,
        "historical_claims": HISTORICAL_CLAIMS,
        "historical_diffs": historical_diffs,
        "rf_reproduced": True,
        "volume_orientation": volume_orientation,
        "split_counts": split_record,
        "thresholds": {
            "h1_pass_if": f"recovery>={H1_REL} OR delta<={H1_ABS}",
            "h1_fail_if": f"delta>{H1_FAIL_DELTA} AND recovery<{H1_FAIL_REL}",
            "else": "BORDERLINE",
        },
        "sanity": sanity,
        "interpretation_limits": [
            "Does not prove PotentialFraud was constructed from reimbursement.",
            "Does not prove benchmark authors intentionally leaked the target.",
            "Does not prove volume is the only signal.",
            "Does not prove real fraud is predictable from reimbursement.",
            "Does not validate or invalidate LEIE.",
            "Does not prove published literature is invalid.",
            "Does not prove the benchmark is fraudulent or improperly created.",
        ],
    }
    (RESULTS_DIR / "experiment_0_results.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )

    pd.DataFrame([
        {
            "scorer": "random_forest_predict_proba",
            "auroc": rf_auroc,
            "ci95_low": rf_ci[0],
            "ci95_high": rf_ci[1],
        },
        {
            "scorer": "total_reimbursed_ranker",
            "auroc": volume_auroc,
            "ci95_low": vol_ci[0],
            "ci95_high": vol_ci[1],
        },
        {
            "scorer": "delta_rf_minus_volume",
            "auroc": delta,
            "ci95_low": delta_ci[0],
            "ci95_high": delta_ci[1],
        },
    ]).to_csv(RESULTS_DIR / "experiment_0_results.csv", index=False)

    # Post-run hash verification of raw/processed inputs
    post_hashes = {
        "modeling_table": sha256_file(TABLE_PATH),
        "raw_files": [sha256_file(p) for p in RAW_FILES],
        "modeling_py": sha256_file(REPO_ROOT / "src" / "modeling.py"),
    }
    run_manifest["status"] = "COMPLETE"
    run_manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    run_manifest["split_counts"] = {
        k: split_record[k]
        for k in [
            "n_total", "n_train", "n_test",
            "train_positive", "test_positive",
            "train_prevalence", "test_prevalence",
        ]
    }
    run_manifest["post_run_input_hashes"] = post_hashes
    run_manifest["gate_a"] = f"GATE_A_{gate_a}"
    run_manifest["h1"] = h1
    (MANIFEST_DIR / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2) + "\n"
    )

    print("=== EXPERIMENT 0 ===")
    print(f"status=COMPLETE  H1={h1}  GATE_A_{gate_a}")
    print(f"RF_AUROC={rf_auroc:.6f}  VOL_AUROC={volume_auroc:.6f}  "
          f"DELTA={delta:.6f}  RECOVERY={recovery:.6f}")
    print(f"RF_CI=[{rf_ci[0]:.6f}, {rf_ci[1]:.6f}]")
    print(f"VOL_CI=[{vol_ci[0]:.6f}, {vol_ci[1]:.6f}]")
    print(f"DELTA_CI=[{delta_ci[0]:.6f}, {delta_ci[1]:.6f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
