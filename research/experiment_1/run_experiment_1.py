#!/usr/bin/env python3
"""
Experiment 1 — feature-family decomposition, within-volume, incremental signal.

Run from repository root:

    research/experiment_0/.venv/bin/python research/experiment_1/run_experiment_1.py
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
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

_EXP_DIR = Path(__file__).resolve().parent
if str(_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(_EXP_DIR))

from feature_sets import (
    EXPECTED_DATASET_SHA256,
    EXPECTED_TEST_PROVIDER_SHA256,
    EXPECTED_TRAIN_PROVIDER_SHA256,
    EXPERIMENT_0_F3_AUROC,
    F0_VOLUME_ONLY,
    F1_NON_VOLUME_SAFE,
    F2_LEAK_FREE_ALL,
    F3_CURRENT_FULL,
    F3_REPRO_TOL,
    hash_feature_list,
    validate_feature_sets,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXP_DIR / "results"
MANIFEST_DIR = EXP_DIR / "manifests"
TABLE_PATH = REPO_ROOT / "data" / "processed" / "provider_modeling_table.csv"

RANDOM_SEED = 42
TEST_SIZE = 0.2
N_BOOTSTRAP = 1000
ID_LIKE_COLS = [
    "claim_id", "policyholder_id", "provider_id", "claim_date",
    "service_type", "diagnosis_group", "state",
    "Provider", "median_claim_date",
]
TARGET = "PotentialFraud"


def sha256_file(path: Path) -> dict:
    if not path.exists():
        return {"path": str(path), "exists": False}
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    try:
        rel = str(path.relative_to(REPO_ROOT))
    except ValueError:
        rel = str(path)
    return {"path": rel, "exists": True, "sha256": h.hexdigest(), "bytes": path.stat().st_size}


def hash_id_list(ids) -> str:
    return hashlib.sha256("\n".join(map(str, ids)).encode("utf-8")).hexdigest()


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


def reconstruct_split(df: pd.DataFrame):
    y = df[TARGET].astype(int)
    feature_cols = [
        c for c in df.columns
        if c not in ID_LIKE_COLS + [TARGET, "rule_based_risk_score"]
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    if feature_cols != F3_CURRENT_FULL:
        raise RuntimeError(
            "Numeric feature order/set != frozen F3. "
            f"got={feature_cols}"
        )
    X = df[feature_cols].fillna(df[feature_cols].median(numeric_only=True)).copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    train_ids = df.loc[X_train.index, "Provider"].astype(str).tolist()
    test_ids = df.loc[X_test.index, "Provider"].astype(str).tolist()
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "train_ids": train_ids,
        "test_ids": test_ids,
        "train_id_sha": hash_id_list(train_ids),
        "test_id_sha": hash_id_list(test_ids),
        "df": df,
    }


def fit_rf(X_train, y_train, X_test, cols):
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    rf.fit(X_train[cols], y_train)
    scores = rf.predict_proba(X_test[cols])[:, 1]
    return scores


def auroc(y, s):
    return float(roc_auc_score(y, s))


def auprc(y, s):
    return float(average_precision_score(y, s))


def stratified_paired_bootstrap(y, score_dict, n_boot, seed):
    y = np.asarray(y)
    names = list(score_dict)
    arrs = {k: np.asarray(v, dtype=float) for k, v in score_dict.items()}
    rng = np.random.RandomState(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    out = {k: np.empty(n_boot) for k in names}
    for i in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos, size=len(pos), replace=True),
            rng.choice(neg, size=len(neg), replace=True),
        ])
        for k in names:
            out[k][i] = roc_auc_score(y[idx], arrs[k][idx])
    return out


def ci95(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def decide_h1a(rec0, d30):
    return "PASS" if (rec0 >= 0.95 or d30 <= 0.030) else "FAIL"


def decide_h1b(d31):
    return "PASS" if d31 >= 0.050 else "FAIL"


def decide_h1c(d32):
    return "PASS" if d32 >= 0.020 else "FAIL"


def f1_recovers_f3(rec1, d31):
    return rec1 >= 0.95 or d31 <= 0.030


def score_gate_b1(h1a, h1b, fa, h1d):
    if h1a == "PASS" and h1b == "PASS":
        return "PASS"
    if h1a == "PASS" and h1b == "FAIL":
        return "PARTIAL"
    if fa and h1d in {"INCONCLUSIVE", "UNDERPOWERED"}:
        return "FAIL"
    if fa and h1d == "FAIL":
        # FB: powered and drop < 0.10 (H1D FAIL means drop < 0.10)
        return "FAIL"
    if h1a == "FAIL" and h1b == "PASS":
        return "PARTIAL"
    return "INCOMPLETE"


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()

    data_hash = sha256_file(TABLE_PATH)
    if data_hash.get("sha256") != EXPECTED_DATASET_SHA256:
        print("EXPERIMENT_1_INVALID — DATASET HASH MISMATCH")
        print(data_hash)
        return 2

    vs = validate_feature_sets()
    print("=== F0 ===", F0_VOLUME_ONLY)
    print("=== F1 ===", F1_NON_VOLUME_SAFE)
    print("=== F2 ===", F2_LEAK_FREE_ALL)
    print("=== F3 ===", F3_CURRENT_FULL)
    print("FEATURE_SET_HASHES", json.dumps(vs["hashes"]))
    if not vs["ok"]:
        print("EXPERIMENT_1_INVALID — FEATURE SET MISMATCH")
        print(vs["errors"])
        return 3

    df = pd.read_csv(TABLE_PATH)
    split = reconstruct_split(df)
    if split["test_id_sha"] != EXPECTED_TEST_PROVIDER_SHA256:
        print("EXPERIMENT_1_INVALID — SPLIT REPRODUCTION FAILURE")
        print("expected", EXPECTED_TEST_PROVIDER_SHA256)
        print("got     ", split["test_id_sha"])
        return 4
    if split["train_id_sha"] != EXPECTED_TRAIN_PROVIDER_SHA256:
        print("EXPERIMENT_1_INVALID — SPLIT REPRODUCTION FAILURE (train)")
        print(split["train_id_sha"])
        return 4

    X_train, X_test = split["X_train"], split["X_test"]
    y_train, y_test = split["y_train"], split["y_test"]

    # Phase 2: F3 control first
    s3 = fit_rf(X_train, y_train, X_test, F3_CURRENT_FULL)
    auc3 = auroc(y_test, s3)
    print(f"F3_CONTROL_AUROC {auc3:.6f}  historical={EXPERIMENT_0_F3_AUROC}  "
          f"abs_diff={abs(auc3 - EXPERIMENT_0_F3_AUROC):.6f}")
    if abs(auc3 - EXPERIMENT_0_F3_AUROC) > F3_REPRO_TOL:
        payload = {
            "experiment_status": "INVALID",
            "reason": "CONTROL_REPRODUCTION_FAILURE",
            "auc_f3": auc3,
            "expected": EXPERIMENT_0_F3_AUROC,
        }
        (RESULTS_DIR / "experiment_1_results.json").write_text(
            json.dumps(payload, indent=2) + "\n"
        )
        print("EXPERIMENT_1_INVALID — CONTROL REPRODUCTION FAILURE")
        return 5

    s0 = fit_rf(X_train, y_train, X_test, F0_VOLUME_ONLY)
    s1 = fit_rf(X_train, y_train, X_test, F1_NON_VOLUME_SAFE)
    s2 = fit_rf(X_train, y_train, X_test, F2_LEAK_FREE_ALL)

    auc0, auc1, auc2 = auroc(y_test, s0), auroc(y_test, s1), auc3
    # auc3 already computed; recompute auc2
    auc2 = auroc(y_test, s2)
    ap0, ap1, ap2, ap3 = (
        auprc(y_test, s0), auprc(y_test, s1),
        auprc(y_test, s2), auprc(y_test, s3),
    )

    d30 = auc3 - auc0
    d31 = auc3 - auc1
    d32 = auc3 - auc2
    d20 = auc2 - auc0
    rec0, rec1, rec2 = auc0 / auc3, auc1 / auc3, auc2 / auc3

    h1a = decide_h1a(rec0, d30)
    h1b = decide_h1b(d31)
    h1c = decide_h1c(d32)
    fa = f1_recovers_f3(rec1, d31)

    # Bootstrap
    boot = stratified_paired_bootstrap(
        y_test.to_numpy(),
        {"F0": s0, "F1": s1, "F2": s2, "F3": s3},
        N_BOOTSTRAP,
        RANDOM_SEED,
    )
    boot_delta = {
        "f3_f0": boot["F3"] - boot["F0"],
        "f3_f1": boot["F3"] - boot["F1"],
        "f3_f2": boot["F3"] - boot["F2"],
        "f2_f0": boot["F2"] - boot["F0"],
    }
    bootstrap_results = {
        "n_bootstrap": N_BOOTSTRAP,
        "seed": RANDOM_SEED,
        "method": "stratified_paired_resample_of_test_rows",
        "ci_f0": ci95(boot["F0"]),
        "ci_f1": ci95(boot["F1"]),
        "ci_f2": ci95(boot["F2"]),
        "ci_f3": ci95(boot["F3"]),
        "ci_delta_f3_f0": ci95(boot_delta["f3_f0"]),
        "ci_delta_f3_f1": ci95(boot_delta["f3_f1"]),
        "ci_delta_f3_f2": ci95(boot_delta["f3_f2"]),
        "ci_incremental_safe_signal": ci95(boot_delta["f2_f0"]),
        "note": "CIs do not redefine point-estimate hypotheses.",
    }
    (RESULTS_DIR / "bootstrap_results.json").write_text(
        json.dumps(bootstrap_results, indent=2) + "\n"
    )

    # Experiment 1B
    train_reimb = split["df"].loc[X_train.index, "total_reimbursed"]
    test_reimb = split["df"].loc[X_test.index, "total_reimbursed"]
    _, edges = pd.qcut(train_reimb, 5, retbins=True, duplicates="drop")
    test_q = pd.cut(test_reimb, bins=edges, include_lowest=True, labels=False)
    n_bins = int(pd.Series(test_q).nunique(dropna=True))
    top_label = n_bins - 1
    y_test_np = y_test.to_numpy()
    s3_np = np.asarray(s3, dtype=float)

    quintile_rows = []
    for q in range(n_bins):
        mask = (test_q.to_numpy() == q)
        n = int(mask.sum())
        n_pos = int(y_test_np[mask].sum())
        n_neg = n - n_pos
        row = {
            "quintile": q,
            "is_top": q == top_label,
            "n": n,
            "n_positive": n_pos,
            "n_negative": n_neg,
            "prevalence": (n_pos / n) if n else None,
            "reportable": n_pos >= 15 and n >= 50,
        }
        if row["reportable"]:
            row["auroc_f3"] = auroc(y_test_np[mask], s3_np[mask])
        else:
            row["auroc_f3"] = None
            row["status"] = "UNDERPOWERED"
        quintile_rows.append(row)

    non_top = test_q.to_numpy() != top_label
    # drop NA cuts if any
    non_top = non_top & pd.notna(test_q).to_numpy()
    pool_n = int(non_top.sum())
    pool_pos = int(y_test_np[non_top].sum())
    powered = pool_pos >= 15
    if powered:
        auc_non_top = auroc(y_test_np[non_top], s3_np[non_top])
        ap_non_top = auprc(y_test_np[non_top], s3_np[non_top])
        drop = auc3 - auc_non_top
        h1d = "PASS" if drop >= 0.10 else "FAIL"
        within_status = "POWERED"
    else:
        auc_non_top = None
        ap_non_top = None
        drop = None
        h1d = "INCONCLUSIVE"
        within_status = "UNDERPOWERED"

    pd.DataFrame(quintile_rows).to_csv(
        RESULTS_DIR / "within_volume_results.csv", index=False
    )

    gate = score_gate_b1(h1a, h1b, fa, h1d)

    h1e = (
        "PASS"
        if (d20 >= 0.020
            and (bootstrap_results["ci_incremental_safe_signal"][0] > 0
                 or bootstrap_results["ci_incremental_safe_signal"][1] < 0)
            and not (bootstrap_results["ci_incremental_safe_signal"][0]
                     <= 0
                     <= bootstrap_results["ci_incremental_safe_signal"][1]))
        else "FAIL"
    )
    # clearer: CI excludes 0
    lo, hi = bootstrap_results["ci_incremental_safe_signal"]
    ci_excludes_0 = (hi < 0) or (lo > 0)
    h1e = "PASS" if (d20 >= 0.020 and ci_excludes_0) else "FAIL"

    family_csv = pd.DataFrame([
        {"set": "F0", "n_features": 13, "auroc": auc0, "auprc": ap0, "recovery": rec0},
        {"set": "F1", "n_features": 12, "auroc": auc1, "auprc": ap1, "recovery": rec1},
        {"set": "F2", "n_features": 25, "auroc": auc2, "auprc": ap2, "recovery": rec2},
        {"set": "F3", "n_features": 32, "auroc": auc3, "auprc": ap3, "recovery": 1.0},
    ])
    family_csv.to_csv(RESULTS_DIR / "feature_family_results.csv", index=False)

    results = {
        "experiment_status": "COMPLETE",
        "gate_b1": gate,
        "label_construction_gate": "UNRESOLVED",
        "auc_f0": auc0,
        "auc_f1": auc1,
        "auc_f2": auc2,
        "auc_f3": auc3,
        "auprc_f0": ap0,
        "auprc_f1": ap1,
        "auprc_f2": ap2,
        "auprc_f3": ap3,
        "recovery_f0": rec0,
        "recovery_f1": rec1,
        "recovery_f2": rec2,
        "delta_f3_f0": d30,
        "delta_f3_f1": d31,
        "delta_f3_f2": d32,
        "incremental_safe_signal": d20,
        "delta_f1_f0_descriptive": auc1 - auc0,
        "ci_f0": bootstrap_results["ci_f0"],
        "ci_f1": bootstrap_results["ci_f1"],
        "ci_f2": bootstrap_results["ci_f2"],
        "ci_f3": bootstrap_results["ci_f3"],
        "ci_delta_f3_f0": bootstrap_results["ci_delta_f3_f0"],
        "ci_delta_f3_f1": bootstrap_results["ci_delta_f3_f1"],
        "ci_delta_f3_f2": bootstrap_results["ci_delta_f3_f2"],
        "ci_incremental_safe_signal": bootstrap_results["ci_incremental_safe_signal"],
        "within_volume_powered": powered,
        "within_volume_status": within_status,
        "within_volume_n": pool_n,
        "within_volume_positives": pool_pos,
        "within_volume_auc": auc_non_top,
        "within_volume_auprc": ap_non_top,
        "within_volume_drop": drop,
        "within_volume_quintiles": quintile_rows,
        "h1a": h1a,
        "h1b": h1b,
        "h1c": h1c,
        "h1d": h1d,
        "h1e": h1e,
        "fa_f1_recovers_f3": fa,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "test_positive": int(y_test.sum()),
        "f3_control_abs_diff": abs(auc3 - EXPERIMENT_0_F3_AUROC),
        "experiment_0_single_col_total_reimbursed_auroc_reference": 0.9394,
    }
    (RESULTS_DIR / "experiment_1_results.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )

    feature_manifest = {
        "F0": {"columns": F0_VOLUME_ONLY, "n": 13, "sha256": hash_feature_list(F0_VOLUME_ONLY)},
        "F1": {"columns": F1_NON_VOLUME_SAFE, "n": 12, "sha256": hash_feature_list(F1_NON_VOLUME_SAFE)},
        "F2": {"columns": F2_LEAK_FREE_ALL, "n": 25, "sha256": hash_feature_list(F2_LEAK_FREE_ALL)},
        "F3": {"columns": F3_CURRENT_FULL, "n": 32, "sha256": hash_feature_list(F3_CURRENT_FULL)},
        "validation": vs,
    }
    (MANIFEST_DIR / "feature_set_manifest.json").write_text(
        json.dumps(feature_manifest, indent=2) + "\n"
    )

    data_manifest = {
        "modeling_table": data_hash,
        "raw_files": [
            sha256_file(REPO_ROOT / "data" / "raw" / p)
            for p in [
                "Train-1542865627584.csv",
                "Train_Beneficiarydata-1542865627584.csv",
                "Train_Inpatientdata-1542865627584.csv",
                "Train_Outpatientdata-1542865627584.csv",
            ]
        ],
        "protocol_files": [
            sha256_file(REPO_ROOT / "docs" / "EXPERIMENT_1_SCOPE.md"),
            sha256_file(REPO_ROOT / "docs" / "EXPERIMENT_1_PROTOCOL.yaml"),
            sha256_file(REPO_ROOT / "docs" / "EXPERIMENT_0_RESULT.md"),
        ],
        "experiment_0_runner": sha256_file(
            REPO_ROOT / "research" / "experiment_0" / "run_experiment_0.py"
        ),
        "experiment_0_results": sha256_file(
            REPO_ROOT / "research" / "experiment_0" / "results" / "experiment_0_results.json"
        ),
        "src_modeling": sha256_file(REPO_ROOT / "src" / "modeling.py"),
    }
    (MANIFEST_DIR / "data_manifest.json").write_text(
        json.dumps(data_manifest, indent=2) + "\n"
    )

    run_manifest = {
        "experiment": "experiment_1",
        "started_at_utc": started,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_capture(),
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
        "split": {
            "train_provider_sha256": split["train_id_sha"],
            "test_provider_sha256": split["test_id_sha"],
            "matched_experiment_0": True,
        },
        "gate_b1": gate,
        "h1": {"H1A": h1a, "H1B": h1b, "H1C": h1c, "H1D": h1d, "H1E": h1e},
        "label_construction_gate": "UNRESOLVED",
    }
    (MANIFEST_DIR / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2) + "\n"
    )

    print("=== EXPERIMENT 1 ===")
    print(f"status=COMPLETE gate_b1={gate}")
    print(f"F0={auc0:.6f} F1={auc1:.6f} F2={auc2:.6f} F3={auc3:.6f}")
    print(f"rec0={rec0:.6f} rec1={rec1:.6f} rec2={rec2:.6f}")
    print(f"d30={d30:.6f} d31={d31:.6f} d32={d32:.6f} d20={d20:.6f}")
    print(f"H1A={h1a} H1B={h1b} H1C={h1c} H1D={h1d} H1E={h1e}")
    print(f"within={within_status} pool_pos={pool_pos} auc_non_top={auc_non_top} drop={drop}")
    return 0


if __name__ == "__main__":
    # Allow `python research/experiment_1/run_experiment_1.py` from repo root
    sys.path.insert(0, str(EXP_DIR))
    sys.exit(main())
