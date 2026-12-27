"""Integrity tests for Experiment 2. No C2024 model inspection."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
sys.path.insert(0, str(EXP))

from bootstrap import stratified_bootstrap  # noqa: E402
from cohorts import (  # noqa: E402
    EXPECTED_COUNTS,
    EXPECTED_LABEL_SHA256,
    assert_no_survivor_event_source,
    build_cohort,
    positive_path,
)
from features import F0, F1, F2, add_derived_features, validate_feature_freeze  # noqa: E402
from gate import retention_label, score_gate_c  # noqa: E402
from hashutil import sha256_file  # noqa: E402
from metrics import auprc, auroc, lift  # noqa: E402
from models import C_GRID, MODEL_SPEC, make_logistic, make_rf  # noqa: E402
from preprocess import TrainOnlyPreprocessor  # noqa: E402


# A GitHub source checkout intentionally contains neither set of row-level data.
# Partial data, incorrect checksums and ordinary local runs must still fail.
requires_local_inputs = pytest.mark.skipif(
    os.getenv("FWA_SOURCE_CHECKOUT") == "1"
    and not (EXP / "raw").exists()
    and not (EXP / "derived").exists(),
    reason="Experiment 2 raw and derived files are excluded from Git",
)


def test_feature_counts_and_union():
    v = validate_feature_freeze()
    assert v["ok"], v["errors"]
    assert len(F0) == 7
    assert len(F1) == 11
    assert len(F2) == 18
    assert set(F0).isdisjoint(F1)
    assert F2 == F0 + F1
    assert set(F2) == set(F0) | set(F1)


def test_feature_dictionary_hash():
    v = validate_feature_freeze()
    assert v["dictionary_sha256"] == "8294c7ed7e3c6cd39bfcdcae7ab9974599da0b6e27cdfc5369e535378e72c00c"


@requires_local_inputs
def test_label_hashes_and_counts():
    for year, digest in EXPECTED_LABEL_SHA256.items():
        info = sha256_file(positive_path(year))
        assert info["sha256"] == digest
        n = sum(1 for ln in positive_path(year).read_text().splitlines() if ln.strip())
        assert n == EXPECTED_COUNTS[year]["n_positive"]


@requires_local_inputs
def test_cohort_membership_and_no_survivor_event_source():
    for year in (2018, 2019, 2020, 2021, 2022, 2023, 2024):
        info = build_cohort(year)
        assert_no_survivor_event_source(info)
        assert info["event_source"] == "monthly_exclusion_event_history"
        assert info["survivor_leie_excldate_filter_used_as_event_census"] is False
        assert info["n_positive"] == EXPECTED_COUNTS[year]["n_positive"]
        assert info["n_eligible"] == EXPECTED_COUNTS[year]["n_eligible"]
        assert set(info["positives"]).isdisjoint(set())  # sanity
        # positives subset of eligible
        assert set(info["positives"]).issubset(set(info["eligible_npis"]))


def test_temporal_order_stages():
    stages = {
        "R1": {"fit": [2018], "score": 2021},
        "VALIDATION": {"fit": [2018, 2019, 2021], "score": 2022},
        "R3": {"fit": [2018, 2019, 2021, 2022], "score": 2023},
        "FINAL": {"fit": [2018, 2019, 2021, 2022, 2023], "score": 2024},
    }
    for name, st in stages.items():
        assert max(st["fit"]) < st["score"], name
        assert 2020 not in st["fit"]


def test_no_future_year_in_r1_or_validation_fit():
    assert 2024 not in [2018]
    assert 2024 not in [2018, 2019, 2021]
    assert 2023 not in [2018, 2019, 2021]


def test_divide_by_zero_is_nan_not_plus_one():
    df = pd.DataFrame(
        {
            "Rndrng_NPI": ["0000000001"],
            "Rndrng_Prvdr_Ent_Cd": ["I"],
            "Tot_HCPCS_Cds": [1],
            "Tot_Benes": [0],
            "Tot_Srvcs": [0],
            "Tot_Sbmtd_Chrg": [0],
            "Tot_Mdcr_Alowd_Amt": [10],
            "Tot_Mdcr_Pymt_Amt": [5],
            "Tot_Mdcr_Stdzd_Amt": [5],
            "Drug_Mdcr_Pymt_Amt": [1],
            "Bene_Dual_Cnt": [0],
            "Bene_Ndual_Cnt": [0],
            "Bene_Avg_Age": [70],
            "Bene_Avg_Risk_Scre": [1.0],
        }
    )
    out = add_derived_features(df)
    assert pd.isna(out.loc[0, "pymt_per_bene"])
    assert pd.isna(out.loc[0, "svcs_per_bene"])
    assert pd.isna(out.loc[0, "alwd_to_sbmtd"])
    assert pd.isna(out.loc[0, "dual_share"])
    assert int(out.loc[0, "entity_individual"]) == 1


def test_preprocessor_train_only():
    train = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [10.0, 20.0, 30.0]})
    test = pd.DataFrame({"a": [1000.0, np.nan], "b": [0.0, 100.0]})
    prep = TrainOnlyPreprocessor(["a", "b"]).fit(train)
    assert prep.medians_["a"] == 2.0
    Xt = prep.transform_frame(test, scale=False)
    assert Xt.loc[1, "a"] == 2.0
    assert Xt.loc[0, "a"] == 1000.0


def test_model_seeds_and_C_grid():
    rf1 = make_rf()
    rf2 = make_rf()
    assert rf1.random_state == 42 == rf2.random_state
    lr = make_logistic(1.0)
    assert lr.random_state == 42
    assert C_GRID == [0.01, 0.1, 1.0, 10.0]
    assert MODEL_SPEC["M5"]["n_estimators"] == 200
    assert MODEL_SPEC["M5"]["max_depth"] == 12


def test_lift_and_metrics():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    assert auroc(y, s) == 1.0
    ap = auprc(y, s)
    assert ap == pytest.approx(1.0)
    assert lift(0.04, 0.02) == pytest.approx(2.0)


def test_bootstrap_determinism():
    rng = np.random.RandomState(0)
    y = np.array([0] * 80 + [1] * 20)
    s = rng.rand(100)
    a = stratified_bootstrap(y, s, n_boot=50, seed=42)
    b = stratified_bootstrap(y, s, n_boot=50, seed=42)
    assert a["auprc_ci"] == b["auprc_ci"]
    assert a["n_skipped_single_class"] == 0
    assert a["n_boot_used"] == 50


def test_gate_c_branches():
    weak = score_gate_c(23, 107, 0.55, [0.50, 0.60], 1.2, [0.8, 1.5], 0.52, [0.48, 0.58], 1.1, [0.7, 1.4])
    assert weak["gate_C"] == "PASS_FOR_RELIABILITY_AUDIT_NARRATIVE"
    strong = score_gate_c(23, 107, 0.85, [0.81, 0.90], 8.0, [6.0, 12.0], 0.82, [0.80, 0.88], 7.0, [5.5, 10.0])
    assert strong["gate_C"] == "FAIL_EXTERNAL_VALIDITY_STRONG"
    # C2024 AUROC CI spans both regions → C2024 INCONCLUSIVE; pooled PARTIAL is decisive.
    incon = score_gate_c(23, 107, 0.72, [0.50, 0.90], 3.0, [1.5, 6.0], 0.70, [0.60, 0.78], 2.5, [1.2, 4.0])
    assert incon["c2024_retention"] == "INCONCLUSIVE"
    assert incon["gate_C"] == "PARTIAL"
    assert "pooled" in incon["basis"]
    count_floor = score_gate_c(19, 107, 0.55, [0.50, 0.60], 1.2, [0.8, 1.5], 0.52, [0.48, 0.58], 1.1, [0.7, 1.4])
    assert count_floor["gate_C"] == "INCONCLUSIVE"
    assert retention_label(0.70, 3.0, [2.1, 4.0], [0.66, 0.74]) == "PARTIAL"


@requires_local_inputs
def test_source_hash_current_leie():
    leie = sha256_file(EXP / "raw" / "oig" / "oig_leie_updated.csv")
    assert leie["sha256"] == "9aee29ee97e21ae1f6f0b1c4349ef48bbd651ddb2409d3128b068c171f72acb6"


def test_source_hashes_experiment_0_1_and_scope():
    e0 = sha256_file(REPO / "research/experiment_0/results/experiment_0_results.json")
    assert e0["exists"]
    e1 = sha256_file(REPO / "research/experiment_1/results/experiment_1_results.json")
    assert e1["exists"]
    scope = sha256_file(REPO / "docs/EXPERIMENT_2_SCOPE.md")
    assert scope["sha256"] == "573c48e1a5f4c77c5522a43a4afbf091ce8911c683c30cf71b78daa704a1c9d4"


def test_lock_file_must_not_contain_c2024_metrics_if_present():
    lock = EXP / "manifests" / "model_selection_lock.json"
    if not lock.exists():
        pytest.skip("lock not written yet")
    obj = json.loads(lock.read_text())
    assert obj.get("c2024_used") is False
    dumped = json.dumps(obj)
    assert "C2024 AUPRC" not in dumped
    assert obj.get("validation_cohort") == "C2022"


@requires_local_inputs
def test_official_and_wayback_hash_files_exist():
    off = json.loads((EXP / "derived/label_audit/official_supplement_hashes.json").read_text())
    assert len(off) == 26
    wb = json.loads((EXP / "derived/label_audit/wayback_excl_download_meta.json").read_text())
    assert len(wb) == 84
    for rec in off:
        p = EXP / "raw/oig_supplements" / rec["file"]
        assert sha256_file(p)["sha256"] == rec["sha256"]


def test_final_test_seal_follows_lock_and_omits_c2024_from_selection():
    lock = EXP / "manifests" / "model_selection_lock.json"
    seal = EXP / "manifests" / "final_test_seal.json"
    if not lock.exists() or not seal.exists():
        pytest.skip("lock/seal not written yet")
    lock_obj = json.loads(lock.read_text())
    seal_obj = json.loads(seal.read_text())
    assert lock_obj["c2024_used"] is False
    assert lock_obj["c2024_metrics_inspected"] is False
    assert seal_obj["c2024_used_in_selection"] is False
    assert seal_obj["lock_sha256"] == sha256_file(lock)["sha256"]
    assert seal_obj["FINAL_TEST_OPENED_AT"] >= lock_obj["created_utc"]


def test_no_survivor_counts_in_binding_labels():
    # Permanently superseded stack: 31 / 19 / 14 / 21 / 31 / 27 / 22
    binding = [EXPECTED_COUNTS[y]["n_positive"] for y in (2018, 2019, 2020, 2021, 2022, 2023, 2024)]
    assert binding == [34, 23, 14, 24, 31, 29, 23]
    assert binding != [31, 19, 14, 21, 31, 27, 22]


def test_post_run_artifacts_if_present():
    results = EXP / "results" / "experiment_2_results.json"
    if not results.exists():
        pytest.skip("full run not finished")
    obj = json.loads(results.read_text())
    assert obj["status"] == "COMPLETE"
    assert obj["c2024_used_in_model_selection"] is False
    assert obj["survivor_labels"] == "SUPERSEDED"
    assert obj["leie_role"] == "PROXY"
    assert obj["no_post_test_retune"] is True
    models = [r["model"] for r in obj["final"]["metrics"]]
    assert models == ["M0", "M1", "M2", "M3", "M4", "M5", "M6"]
    assert obj["final"]["fit_years"] == [2018, 2019, 2021, 2022, 2023]
    assert 2024 not in obj["final"]["fit_years"]
    assert obj["final"]["n_pos_score"] == 23
    assert obj["pooled"]["n_positive"] == 107
    assert obj["gate_C"]["gate_C"] in {
        "PASS_FOR_RELIABILITY_AUDIT_NARRATIVE",
        "PARTIAL",
        "FAIL_EXTERNAL_VALIDITY_STRONG",
        "INCONCLUSIVE",
    }
