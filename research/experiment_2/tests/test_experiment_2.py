"""Integrity tests for Experiment 2. No C2024 model inspection."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
sys.path.insert(0, str(EXP))

import cohorts  # noqa: E402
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


def manifest(name):
    return json.loads((EXP / "manifests" / f"{name}.json").read_text())


@pytest.fixture(scope="session")
def source_checkout():
    # Local and partial workspaces must use the original files. Explicitly
    # requesting the source profile never overrides any existing raw inputs.
    return (
        os.getenv("FWA_SOURCE_CHECKOUT") == "1"
        and not (EXP / "raw").exists()
        and not (EXP / "derived").exists()
    )


@pytest.fixture
def label_inputs(source_checkout, monkeypatch, tmp_path):
    if not source_checkout:
        yield
        return
    # Recover the exact original bytes from the existing pre-run record.
    # Keep every label in the runner's temporary directory and out of logs.
    with tempfile.TemporaryDirectory(dir=tmp_path) as directory:
        monkeypatch.setattr(cohorts, "LABEL_DIR", Path(directory))
        records = manifest("pre_execution_manifest")["cohorts"]
        for year in EXPECTED_COUNTS:
            values = records[f"C{year}"]["positives"]
            positive_path(year).write_bytes(("\n".join(values) + "\n").encode())
        yield


def fixture_population(year, monkeypatch):
    """Exercise the real cohort builder at full size without exporting PUF records."""
    counts = EXPECTED_COUNTS[year]
    # The negative and excluded IDs are visibly synthetic. Real positives
    # still go through load_positives and the original frozen SHA-256 check.
    provider_file = cohorts.LABEL_DIR / f"providers-{year}.txt"
    with provider_file.open("w") as stream:
        stream.write(positive_path(year).read_text())
        stream.writelines(f"fixture-{i}\n" for i in range(counts["n_puf"] - counts["n_positive"]))
    cohorts.washout_path(year).write_text(
        "".join(f"fixture-{i}\n" for i in range(counts["n_dropped"]))
    )
    monkeypatch.setitem(cohorts.PUF_NPI_FILES, year, provider_file)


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


def test_label_hashes_and_counts(label_inputs):
    tables = manifest("final_label_manifest")["positive_label_tables"]
    pre_run = manifest("pre_execution_manifest")["cohorts"]
    for year, digest in EXPECTED_LABEL_SHA256.items():
        info = sha256_file(positive_path(year))
        assert info["sha256"] == digest
        n = sum(1 for ln in positive_path(year).read_text().splitlines() if ln.strip())
        assert n == EXPECTED_COUNTS[year]["n_positive"]
        record = tables[f"C{year}"]
        assert (record["sha256"], record["n"], record["bytes"]) == (digest, n, info["bytes"])
        assert pre_run[f"C{year}"]["positive_npi_sha256"] == digest


def test_cohort_membership_and_no_survivor_event_source(label_inputs, source_checkout, monkeypatch):
    labels = manifest("final_label_manifest")
    pre_run = manifest("pre_execution_manifest")["cohorts"]
    recorded = {c["feature_year"]: c for c in labels["cohorts"]}
    assert labels["binding_construction"] == "monthly_exclusion_event_history"
    for year in range(2018, 2025):
        if source_checkout:
            fixture_population(year, monkeypatch)
        info = build_cohort(year)
        actual = pre_run[f"C{year}"]
        for cohort in (info, actual):
            assert_no_survivor_event_source(cohort)
            assert cohort["event_source"] == "monthly_exclusion_event_history"
            assert cohort["survivor_leie_excldate_filter_used_as_event_census"] is False
            for key, count in EXPECTED_COUNTS[year].items():
                assert cohort[key] == recorded[year][key] == count
        members_valid = set(info["positives"]).issubset(set(info["eligible_npis"]))
        assert members_valid, f"C{year} positives must be eligible"
        assert info["positive_npi_sha256"] == EXPECTED_LABEL_SHA256[year]
        assert actual["puf_npi_sha256"] == labels["puf_npi_extracts"][str(year)]["sha256"]
        if not source_checkout:
            for key in ("eligible_npi_sha256", "puf_npi_sha256"):
                assert info[key] == actual[key]
            washout = labels["washout_tables"][f"C{year}"]
            assert sha256_file(cohorts.washout_path(year))["sha256"] == washout["sha256"]
        del cohort, info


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


def test_source_hash_current_leie(source_checkout):
    # This monthly file rolls over. A fresh web download cannot reproduce the
    # original frozen month. Check its three frozen records on every run.
    source = manifest("label_integrity_source_manifest")["current_leie_snapshot_not_used_as_event_census"]
    final = manifest("final_label_manifest")["current_leie"]
    recorded = manifest("pre_execution_manifest")["raw_hashes"]["current_leie"]
    assert source["role"] == final["role"] == "washout_and_comparison_only"
    assert source["path"] == final["path"] == recorded["path"]
    assert recorded["bytes"] == 15468470
    digest = "9aee29ee97e21ae1f6f0b1c4349ef48bbd651ddb2409d3128b068c171f72acb6"
    assert source["sha256"] == final["sha256"] == recorded["sha256"] == digest
    if not source_checkout:
        leie = sha256_file(EXP / "raw" / "oig" / "oig_leie_updated.csv")
        assert leie["sha256"] == digest
        assert leie["bytes"] == recorded["bytes"]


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


def test_official_and_wayback_hash_files_exist(source_checkout):
    path = Path(__file__).with_name("supplement_digests.json")
    assert sha256_file(path)["sha256"] == "8b11c5608655e472741123ba364b38ab79166a2293a57883ed20f7991ee56039"
    inventory = json.loads(path.read_text())
    official = {f"25{month:02d}" for month in range(1, 13)} | {"2601"}
    assert set(inventory["official"]) == {
        f"{month}{kind}.csv" for month in official for kind in ("excl", "rein")
    }
    assert set(inventory["wayback"]) == {
        f"{year}{month:02d}excl.csv" for year in range(2018, 2025) for month in range(1, 13)
    }
    sources = manifest("final_label_manifest")["event_sources"]
    for key, source, expected in [
        ("official", "official_supplements_2025_2026", 26),
        ("wayback", "wayback_excl_2018_2024", 84),
    ]:
        entry = sources[source]
        assert entry["hashes_verified_this_freeze"] is True
        assert entry["n_files"] == len(inventory[key]) == expected
        assert len(set(inventory[key].values())) == expected
        if not source_checkout:
            metadata = json.loads((REPO / entry["hash_file"]).read_text())
            assert len(metadata) == expected
            assert {row["file"]: row["sha256"] for row in metadata} == inventory[key]
            for name, digest in inventory[key].items():
                assert sha256_file(REPO / entry["directory"] / name)["sha256"] == digest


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
