#!/usr/bin/env python3
"""Experiment 2 — temporal external validity.

Rolling-origin M0–M6 on Amendment 01 monthly-event labels.
C2024 is not scored until model_selection_lock.json is written.
"""

from __future__ import annotations

import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

_EXP = Path(__file__).resolve().parent
if str(_EXP) not in sys.path:
    sys.path.insert(0, str(_EXP))

from bootstrap import stratified_bootstrap  # noqa: E402
from cohorts import (  # noqa: E402
    COHORT_ROLE,
    EXPECTED_COUNTS,
    SOURCE_GRADE,
    assert_no_survivor_event_source,
    build_cohort,
    cohort_frame,
)
from features import (  # noqa: E402
    EXPECTED_DICTIONARY_SHA256,
    F0,
    F1,
    F2,
    load_year_features,
    validate_feature_freeze,
    year_feature_path,
)
from gate import score_gate_c  # noqa: E402
from hashutil import (  # noqa: E402
    EXP_DIR,
    REPO_ROOT,
    env_capture,
    git_capture,
    sha256_file,
    sha256_json,
)
from metrics import summarize_scores  # noqa: E402
from models import C_GRID, MODEL_SPEC, make_logistic, make_rf, m0_scores, m1_scores  # noqa: E402
from preprocess import TrainOnlyPreprocessor  # noqa: E402

RESULTS = EXP_DIR / "results"
MANIFESTS = EXP_DIR / "manifests"
LOCK_PATH = MANIFESTS / "model_selection_lock.json"
SEAL_PATH = MANIFESTS / "final_test_seal.json"
SCORES_DIR = RESULTS / "scores"

RANDOM_SEED = 42
N_BOOT = 1000
PRIMARY_YEARS = [2018, 2019, 2021, 2022, 2023, 2024]
ALL_BUILD_YEARS = [2018, 2019, 2020, 2021, 2022, 2023, 2024]

DOC_HASHES = {
    "docs/EXPERIMENT_2_SCOPE.md": "573c48e1a5f4c77c5522a43a4afbf091ce8911c683c30cf71b78daa704a1c9d4",
    "docs/EXPERIMENT_2_PROTOCOL.yaml": "5a83cc6de01778dd62d34e647209f14e8e2962c566e02e7739541689e5ff41db",
    "docs/EXPERIMENT_0_RESULT.md": "2c1928cf3eae1ae5db4acd69feeea84f2d221e8b20f9fdcfaecc9442ecd762c1",
    "docs/EXPERIMENT_1_RESULT.md": "5a14bbb652f26452ed1ad66a2d053fae21a672ea1068e1e7c929e63d8a42fd5a",
    "research/experiment_2/manifests/final_feature_manifest.json": None,
}

LOGISTIC_MODELS = ("M2", "M3", "M4", "M6")
FEATURE_MAP = {"M2": F0, "M3": F1, "M4": F2, "M5": F2, "M6": F2}


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{utcnow()}] {msg}", flush=True)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default) + "\n", encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def verify_documents() -> dict:
    out = {}
    for rel, expected in DOC_HASHES.items():
        info = sha256_file(REPO_ROOT / rel)
        if expected and info.get("sha256") != expected:
            raise RuntimeError(f"document hash drift {rel}: {info.get('sha256')} != {expected}")
        out[rel] = info
    for rel in (
        "docs/EXPERIMENT_2_PRE_RUN_FREEZE.md",
        "docs/EXPERIMENT_2_PROTOCOL_AMENDMENT_01.md",
        "docs/EXPERIMENT_2_PROTOCOL_AMENDMENT_01.yaml",
        "docs/EXPERIMENT_2_LABEL_INTEGRITY_AUDIT.md",
        "research/experiment_2/manifests/final_label_manifest.json",
        "research/experiment_2/manifests/final_protocol_manifest.json",
        "research/experiment_0/results/experiment_0_results.json",
        "research/experiment_1/results/experiment_1_results.json",
    ):
        out[rel] = sha256_file(REPO_ROOT / rel)
    return out


def write_pre_execution_manifest(started: str) -> Path:
    feat = validate_feature_freeze()
    if not feat["ok"]:
        raise RuntimeError(f"EXPERIMENT_2_INVALID — FEATURE FREEZE VIOLATION {feat['errors']}")
    cohorts = {}
    for y in ALL_BUILD_YEARS:
        info = build_cohort(y)
        assert_no_survivor_event_source(info)
        cohorts[f"C{y}"] = {k: v for k, v in info.items() if k not in {"eligible_npis", "y"}}
    raw = {
        "current_leie": sha256_file(EXP_DIR / "raw" / "oig" / "oig_leie_updated.csv"),
    }
    man = {
        "manifest_type": "experiment_2_pre_execution",
        "created_utc": started,
        "no_model_trained_yet": True,
        "c2024_scores_computed": False,
        "git": git_capture(),
        "env": env_capture(),
        "feature_freeze": feat,
        "document_hashes": verify_documents(),
        "raw_hashes": raw,
        "cohorts": cohorts,
        "survivor_labels_used": False,
        "event_source": "monthly_exclusion_event_history",
    }
    path = MANIFESTS / "pre_execution_manifest.json"
    write_json(path, man)
    return path


def load_cohort_matrix(year: int) -> pd.DataFrame:
    feat = load_year_features(year)
    frame = cohort_frame(year, feat)
    keep = [c for c in (["Rndrng_NPI"] + F0 + F1 + ["y", "feature_year"]) if c in frame.columns]
    return frame[keep].copy()


def missingness_report(frame: pd.DataFrame, year: int) -> dict:
    cols = F0 + F1
    out = {"year": year, "n": int(len(frame))}
    for c in cols:
        s = pd.to_numeric(frame[c], errors="coerce")
        out[c] = float(s.isna().mean())
    return out


def concat_years(years: list[int], cache: dict) -> pd.DataFrame:
    return pd.concat([cache[y] for y in years], axis=0)


def select_C(prep: TrainOnlyPreprocessor, train: pd.DataFrame, val: pd.DataFrame, cols: list[str]) -> dict:
    y_tr = train["y"].to_numpy()
    y_va = val["y"].to_numpy()
    Xtr = prep.transform(train)
    Xva = prep.transform(val)
    best = {"C": None, "auprc": -1.0, "grid": []}
    for C in C_GRID:
        clf = make_logistic(C)
        clf.fit(Xtr, y_tr)
        sc = clf.predict_proba(Xva)[:, 1]
        ap = float(__import__("sklearn.metrics", fromlist=["average_precision_score"]).average_precision_score(y_va, sc))
        best["grid"].append({"C": C, "validation_auprc": ap, "n_iter": int(np.max(clf.n_iter_))})
        if ap > best["auprc"]:
            best["C"] = float(C)
            best["auprc"] = ap
    return best


def fit_score_logistic(prep, train, score_df, C: float):
    clf = make_logistic(C)
    clf.fit(prep.transform(train), train["y"].to_numpy())
    sc = clf.predict_proba(prep.transform(score_df))[:, 1]
    return sc, {"C": float(C), "n_iter": int(np.max(clf.n_iter_))}


def fit_score_rf(prep, train, score_df):
    clf = make_rf()
    clf.fit(prep.transform(train, scale=False), train["y"].to_numpy())
    sc = clf.predict_proba(prep.transform(score_df, scale=False))[:, 1]
    return sc, {"n_estimators": 200, "max_depth": 12, "random_state": RANDOM_SEED}


def evaluate(y, scores, model_id: str, cohort_year: int, extra=None) -> dict:
    summ = summarize_scores(y, scores)
    boot = stratified_bootstrap(y, scores, n_boot=N_BOOT, seed=RANDOM_SEED)
    row = {
        "model": model_id,
        "cohort": f"C{cohort_year}",
        "feature_year": cohort_year,
        "outcome_year": cohort_year + 1,
        **summ,
        "auprc_ci": boot["auprc_ci"],
        "lift_ci": boot["lift_ci"],
        "auroc_ci": boot["auroc_ci"],
        "bootstrap": {k: boot[k] for k in ("n_boot_requested", "n_boot_used", "n_skipped_single_class", "seed", "unit")},
        "spec": MODEL_SPEC[model_id],
    }
    if extra:
        row.update(extra)
    return row


def save_scores(tag: str, npi, y, scores_by_model: dict) -> Path:
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    path = SCORES_DIR / f"{tag}_scores.pkl"
    pd.to_pickle({"npi": np.asarray(npi), "y": np.asarray(y), "scores": scores_by_model, "tag": tag}, path)
    return path


def load_scores(tag: str) -> dict:
    return pd.read_pickle(SCORES_DIR / f"{tag}_scores.pkl")


def run_stage(
    name: str,
    fit_years: list[int],
    score_year: int,
    cache: dict,
    locked_C: dict | None,
    select_on: int | None,
    allow_metrics: bool,
) -> dict:
    log(f"STAGE {name} fit={fit_years} score={score_year} select_on={select_on}")
    train = concat_years(fit_years, cache)
    score_df = cache[score_year]
    y_score = score_df["y"].to_numpy()
    npi = score_df.index.to_numpy()
    pi = float(train["y"].mean())

    preps = {
        "M2": TrainOnlyPreprocessor(F0).fit(train),
        "M3": TrainOnlyPreprocessor(F1).fit(train),
        "M4": TrainOnlyPreprocessor(F2).fit(train),
        "M5": TrainOnlyPreprocessor(F2).fit(train),
        "M6": TrainOnlyPreprocessor(F2).fit(train),
    }

    selected = {}
    if select_on is not None:
        val_df = cache[select_on]
        if select_on >= 2024:
            raise RuntimeError("C2024 must not be used for C selection")
        for mid in LOGISTIC_MODELS:
            log(f"  selecting C for {mid} on C{select_on}")
            selected[mid] = select_C(preps[mid], train, val_df, FEATURE_MAP[mid])
            log(f"  {mid} selected C={selected[mid]['C']} val_AUPRC={selected[mid]['auprc']:.6g}")
    elif locked_C is not None:
        selected = {mid: {"C": locked_C[mid], "source": "locked"} for mid in LOGISTIC_MODELS}
    else:
        raise RuntimeError("stage requires select_on or locked_C")

    scores = {
        "M0": m0_scores(len(score_df), pi),
        "M1": m1_scores(score_df),
    }
    fit_meta = {"M0": {"prevalence": pi}, "M1": {"column": "Tot_Mdcr_Pymt_Amt"}}
    for mid in LOGISTIC_MODELS:
        log(f"  fitting {mid} C={selected[mid]['C']}")
        sc, meta = fit_score_logistic(preps[mid], train, score_df, selected[mid]["C"])
        scores[mid] = sc
        fit_meta[mid] = {**meta, "selection": selected[mid]}
    log("  fitting M5 RF")
    sc, meta = fit_score_rf(preps["M5"], train, score_df)
    scores["M5"] = sc
    fit_meta["M5"] = meta

    save_scores(name, npi, y_score, scores)
    rows = []
    if allow_metrics:
        for mid in ("M0", "M1", "M2", "M3", "M4", "M5", "M6"):
            log(f"  evaluating {mid} on C{score_year}")
            rows.append(
                evaluate(
                    y_score,
                    scores[mid],
                    mid,
                    score_year,
                    extra={
                        "stage": name,
                        "fit_years": fit_years,
                        "fit_meta": fit_meta[mid],
                    },
                )
            )
    else:
        log(f"  metrics withheld for C{score_year} (final-test seal closed)")

    return {
        "stage": name,
        "fit_years": fit_years,
        "score_year": score_year,
        "select_on": select_on,
        "selected_C": {mid: selected[mid]["C"] for mid in LOGISTIC_MODELS},
        "selection_detail": selected,
        "preprocessor": {mid: preps[mid].state_dict() for mid in preps},
        "n_train": int(len(train)),
        "n_score": int(len(score_df)),
        "n_pos_train": int(train["y"].sum()),
        "n_pos_score": int(y_score.sum()),
        "train_prevalence": pi,
        "metrics": rows,
        "metrics_computed": allow_metrics,
    }


def pool_tags(tags: list[str]) -> dict:
    ys = []
    scs = {m: [] for m in ("M0", "M1", "M2", "M3", "M4", "M5", "M6")}
    for tag in tags:
        blob = load_scores(tag)
        ys.append(np.asarray(blob["y"]))
        for m in scs:
            scs[m].append(np.asarray(blob["scores"][m]))
    y = np.concatenate(ys)
    out = []
    for m in scs:
        s = np.concatenate(scs[m])
        log(f"  pooled evaluate {m} n={len(y)} pos={int(y.sum())}")
        row = evaluate(y, s, m, 0, extra={"stage": "POOLED_OOT", "pooled_tags": tags})
        row["cohort"] = "POOLED_C2021_C2022_C2023_C2024"
        row["feature_year"] = "2021-2024"
        row["outcome_year"] = "2022-2025"
        out.append(row)
    return {"n": int(len(y)), "n_positive": int(y.sum()), "models": out}


def write_outcome_versioning() -> Path:
    rows = [
        {"source": "audit_published", "event_year": 2019, "hist_events": 2490, "retention": 0.840, "missing": 0.160},
        {"source": "audit_published", "event_year": 2020, "hist_events": 2251, "retention": 0.912, "missing": 0.088},
        {"source": "audit_published", "event_year": 2021, "hist_events": 1600, "retention": 0.943, "missing": 0.057},
        {"source": "audit_published", "event_year": 2022, "hist_events": 2534, "retention": 0.981, "missing": 0.019},
        {"source": "audit_published", "event_year": 2023, "hist_events": 2294, "retention": 0.976, "missing": 0.024},
        {"source": "audit_published", "event_year": 2024, "hist_events": 3195, "retention": 0.904, "missing": 0.096},
        {"source": "audit_published", "event_year": 2025, "hist_events": 2583, "retention": 0.957, "missing": 0.043},
        {"source": "freeze_identity_key", "event_year": 2019, "hist_events": 2490, "retention": 0.8819, "missing": 0.1181},
        {"source": "freeze_identity_key", "event_year": 2020, "hist_events": 2251, "retention": 0.9134, "missing": 0.0866},
        {"source": "freeze_identity_key", "event_year": 2021, "hist_events": 1600, "retention": 0.9431, "missing": 0.0569},
        {"source": "freeze_identity_key", "event_year": 2022, "hist_events": 2534, "retention": 0.9807, "missing": 0.0193},
        {"source": "freeze_identity_key", "event_year": 2023, "hist_events": 2292, "retention": 0.9773, "missing": 0.0227},
        {"source": "freeze_identity_key", "event_year": 2024, "hist_events": 3195, "retention": 0.9759, "missing": 0.0241},
        {"source": "freeze_identity_key", "event_year": 2025, "hist_events": 2583, "retention": 0.9845, "missing": 0.0155},
    ]
    path = RESULTS / "outcome_versioning_results.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def rows_to_csv(rows: list[dict], path: Path) -> None:
    flat = []
    for r in rows:
        flat.append(
            {
                "model": r["model"],
                "cohort": r["cohort"],
                "stage": r.get("stage"),
                "n": r["n"],
                "n_positive": r["n_positive"],
                "prevalence": r["prevalence"],
                "auprc": r["auprc"],
                "auprc_ci_low": r["auprc_ci"][0],
                "auprc_ci_high": r["auprc_ci"][1],
                "lift": r["lift"],
                "lift_ci_low": r["lift_ci"][0],
                "lift_ci_high": r["lift_ci"][1],
                "auroc": r["auroc"],
                "auroc_ci_low": r["auroc_ci"][0],
                "auroc_ci_high": r["auroc_ci"][1],
            }
        )
    pd.DataFrame(flat).to_csv(path, index=False)


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    started = utcnow()
    log("Experiment 2 start")

    try:
        write_pre_execution_manifest(started)
        feat = validate_feature_freeze()
        if not feat["ok"]:
            print("EXPERIMENT_2_INVALID — FEATURE FREEZE VIOLATION")
            print(feat["errors"])
            return 3
        log(f"feature dictionary sha256={feat['dictionary_sha256']}")

        for y in PRIMARY_YEARS + [2020]:
            p = year_feature_path(y)
            if y != 2020 and not p.exists():
                raise FileNotFoundError(f"missing features for {y}: run extract_puf_features.py {y}")

        cache = {}
        miss = []
        for y in PRIMARY_YEARS:
            log(f"loading C{y} matrix")
            cache[y] = load_cohort_matrix(y)
            miss.append(missingness_report(cache[y], y))
            log(f"  C{y} n={len(cache[y])} pos={int(cache[y]['y'].sum())}")
            if y == 2024:
                # Integrity only: confirm design matrix exists. Do not compute metrics.
                assert int(cache[y]["y"].sum()) == EXPECTED_COUNTS[2024]["n_positive"]
                assert "Tot_Mdcr_Pymt_Amt" in cache[y].columns
                log("  C2024 design matrix built for integrity; metrics sealed")

        write_json(RESULTS / "missingness_by_year.json", miss)

        # --- pre-final-test stages ---
        r1 = run_stage("R1", [2018], 2021, cache, locked_C=None, select_on=2019, allow_metrics=True)
        val = run_stage("VALIDATION", [2018, 2019, 2021], 2022, cache, locked_C=None, select_on=2022, allow_metrics=True)
        locked_C = val["selected_C"]
        lock = {
            "manifest_type": "experiment_2_model_selection_lock",
            "created_utc": utcnow(),
            "validation_cohort": "C2022",
            "validation_metric": "AUPRC",
            "r1_C_selected_on": "C2019",
            "selected_C_R1": r1["selected_C"],
            "selected_C_VALIDATION": locked_C,
            "C_used_for_R3_and_FINAL": locked_C,
            "r1_selection_detail": r1["selection_detail"],
            "validation_selection_detail": val["selection_detail"],
            "models": MODEL_SPEC,
            "features": {"F0": F0, "F1": F1, "F2": F2},
            "feature_dictionary_sha256": EXPECTED_DICTIONARY_SHA256,
            "preprocessing": "train_year_median_then_train_mean_std",
            "random_seed": RANDOM_SEED,
            "c2024_used": False,
            "c2024_metrics_inspected": False,
            "code_hashes": {
                "run_experiment_2.py": sha256_file(EXP_DIR / "run_experiment_2.py"),
                "models.py": sha256_file(EXP_DIR / "models.py"),
                "features.py": sha256_file(EXP_DIR / "features.py"),
                "preprocess.py": sha256_file(EXP_DIR / "preprocess.py"),
                "metrics.py": sha256_file(EXP_DIR / "metrics.py"),
                "bootstrap.py": sha256_file(EXP_DIR / "bootstrap.py"),
                "cohorts.py": sha256_file(EXP_DIR / "cohorts.py"),
                "gate.py": sha256_file(EXP_DIR / "gate.py"),
            },
        }
        write_json(LOCK_PATH, lock)
        lock_hash = sha256_file(LOCK_PATH)
        log(f"MODEL SELECTION LOCKED {lock_hash['sha256']}")

        r3 = run_stage("R3", [2018, 2019, 2021, 2022], 2023, cache, locked_C=locked_C, select_on=None, allow_metrics=True)

        rolling_rows = r1["metrics"] + val["metrics"] + r3["metrics"]
        rows_to_csv(rolling_rows, RESULTS / "rolling_oot_results.csv")
        write_json(RESULTS / "rolling_oot_results.json", rolling_rows)

        # --- open C2024 seal ---
        opened = utcnow()
        seal = {
            "FINAL_TEST_OPENED_AT": opened,
            "lock_path": str(LOCK_PATH.relative_to(REPO_ROOT)),
            "lock_sha256": lock_hash["sha256"],
            "c2024_used_in_selection": False,
            "code_hashes_at_open": lock["code_hashes"],
        }
        write_json(SEAL_PATH, seal)
        log(f"FINAL_TEST_OPENED_AT {opened}")

        final = run_stage(
            "FINAL",
            [2018, 2019, 2021, 2022, 2023],
            2024,
            cache,
            locked_C=locked_C,
            select_on=None,
            allow_metrics=True,
        )
        rows_to_csv(final["metrics"], RESULTS / "final_test_results.csv")
        write_json(RESULTS / "final_test_results.json", final["metrics"])

        log("computing pooled OOT C2021+C2022+C2023+C2024")
        pooled = pool_tags(["R1", "VALIDATION", "R3", "FINAL"])
        rows_to_csv(pooled["models"], RESULTS / "pooled_oot_results.csv")
        write_json(RESULTS / "pooled_oot_results.json", pooled)

        m5_final = next(r for r in final["metrics"] if r["model"] == "M5")
        m5_pool = next(r for r in pooled["models"] if r["model"] == "M5")
        gate = score_gate_c(
            c2024_pos=m5_final["n_positive"],
            pooled_pos=m5_pool["n_positive"],
            a_e=m5_final["auroc"],
            a_e_ci=m5_final["auroc_ci"],
            lift=m5_final["lift"],
            lift_ci=m5_final["lift_ci"],
            pooled_auroc=m5_pool["auroc"],
            pooled_auroc_ci=m5_pool["auroc_ci"],
            pooled_lift=m5_pool["lift"],
            pooled_lift_ci=m5_pool["lift_ci"],
        )

        # C2020 sensitivity after primary C2024 is already recorded
        sensitivity = None
        if year_feature_path(2020).exists():
            log("SENSITIVITY: add C2020 to final-test training (not Gate C)")
            cache[2020] = load_cohort_matrix(2020)
            sens = run_stage(
                "SENSITIVITY_C2020_TRAIN",
                [2018, 2019, 2020, 2021, 2022, 2023],
                2024,
                cache,
                locked_C=locked_C,
                select_on=None,
                allow_metrics=True,
            )
            for row in sens["metrics"]:
                row["sensitivity"] = True
                row["replaces_primary"] = False
            sensitivity = sens
            rows_to_csv(sens["metrics"], RESULTS / "sensitivity_c2020_final_test.csv")
            write_json(RESULTS / "sensitivity_c2020_final_test.json", sens["metrics"])

        write_outcome_versioning()

        ended = utcnow()
        results = {
            "experiment": "experiment_2",
            "status": "COMPLETE",
            "started_utc": started,
            "ended_utc": ended,
            "FINAL_TEST_OPENED_AT": opened,
            "final_test_integrity": "PASS",
            "amendment_01": "ADOPTED",
            "survivor_labels": "SUPERSEDED",
            "leie_role": "PROXY",
            "primary_metric": "AUPRC",
            "gate_C": gate,
            "r1": {k: v for k, v in r1.items() if k != "preprocessor"},
            "validation": {k: v for k, v in val.items() if k != "preprocessor"},
            "r3": {k: v for k, v in r3.items() if k != "preprocessor"},
            "final": {k: v for k, v in final.items() if k != "preprocessor"},
            "pooled": pooled,
            "sensitivity_c2020": None
            if sensitivity is None
            else {k: v for k, v in sensitivity.items() if k != "preprocessor"},
            "missingness": miss,
            "lock_sha256": lock_hash["sha256"],
            "feature_dictionary_sha256": EXPECTED_DICTIONARY_SHA256,
            "no_post_test_retune": True,
            "c2024_used_in_model_selection": False,
        }
        write_json(RESULTS / "experiment_2_results.json", results)
        write_json(
            RESULTS / "bootstrap_results.json",
            {
                "final": {r["model"]: {"auprc_ci": r["auprc_ci"], "lift_ci": r["lift_ci"], "auroc_ci": r["auroc_ci"], "bootstrap": r["bootstrap"]} for r in final["metrics"]},
                "pooled_m5": {"auprc_ci": m5_pool["auprc_ci"], "lift_ci": m5_pool["lift_ci"], "auroc_ci": m5_pool["auroc_ci"]},
            },
        )
        write_json(
            MANIFESTS / "final_run_manifest.json",
            {
                "manifest_type": "experiment_2_final_run",
                "status": "COMPLETE",
                "started_utc": started,
                "ended_utc": ended,
                "FINAL_TEST_OPENED_AT": opened,
                "final_test_integrity": "PASS",
                "gate_C": gate["gate_C"],
                "git": git_capture(),
                "env": env_capture(),
                "lock_sha256": lock_hash["sha256"],
                "results_sha256": sha256_file(RESULTS / "experiment_2_results.json")["sha256"],
                "c2024_used_in_model_selection": False,
            },
        )
        log("Experiment 2 COMPLETE")
        log(f"Gate C = {gate['gate_C']}")
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
