"""Amendment 01 / Option-2 cohort membership. No models."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from hashutil import EXP_DIR, hash_id_list, sha256_file

LABEL_DIR = EXP_DIR / "derived" / "freeze" / "labels"
NPI_DIR = EXP_DIR / "derived" / "npi_sets"
LABEL_MANIFEST_PATH = EXP_DIR / "manifests" / "final_label_manifest.json"

PUF_NPI_FILES = {
    2018: NPI_DIR / "puf_2018_npis.txt",
    2019: NPI_DIR / "puf_2019_npis.txt",
    2020: NPI_DIR / "puf_2020_npis.txt",
    2021: NPI_DIR / "puf_2021_npis.txt",
    2022: NPI_DIR / "puf_2022_npis.txt",
    2023: NPI_DIR / "puf_2023official_npis.txt",
    2024: NPI_DIR / "puf_2024_npis.txt",
}

EXPECTED_LABEL_SHA256 = {
    2018: "8aefd6f1729f27bb1eea2aa8d915d10b7a5196ed78b7858cc15910d5a8ee992c",
    2019: "77a15a9b28fead4b351978b854d048267c63635d55bbe6ce37c6b4951590d1b2",
    2020: "bb57d1adeba0a5e8a8ff016dcda2f9b438c8ee5e34ebd6d4d99b549e1847c43a",
    2021: "b68f00ad64b958e75bcfedda5571f1ca9ec4449ba6901b903ccd6dcc380d823f",
    2022: "c2f013e60402e0624df34dd66c2da032785f54a180e7fded2dcd723b8c970a59",
    2023: "c0b2582006aa054b361d1a2d483515fc7135d12a31b81d1d9987059e1443996f",
    2024: "5af7fdfaba373c813468ee1fd4d975870b6abde247718fc32200589ddc3e4604",
}

EXPECTED_COUNTS = {
    2018: {"n_puf": 1121462, "n_dropped": 26, "n_eligible": 1121436, "n_positive": 34},
    2019: {"n_puf": 1155870, "n_dropped": 22, "n_eligible": 1155848, "n_positive": 23},
    2020: {"n_puf": 1161542, "n_dropped": 22, "n_eligible": 1161520, "n_positive": 14},
    2021: {"n_puf": 1198754, "n_dropped": 18, "n_eligible": 1198736, "n_positive": 24},
    2022: {"n_puf": 1230293, "n_dropped": 29, "n_eligible": 1230264, "n_positive": 31},
    2023: {"n_puf": 1259343, "n_dropped": 26, "n_eligible": 1259317, "n_positive": 29},
    2024: {"n_puf": 1296739, "n_dropped": 36, "n_eligible": 1296703, "n_positive": 23},
}

SOURCE_GRADE = {
    2018: "B",
    2019: "B",
    2020: "B",
    2021: "B",
    2022: "B",
    2023: "B",
    2024: "A_plus_B",
}

COHORT_ROLE = {
    2018: "initial_train_origin",
    2019: "initial_train_and_inner_validation_for_C2021",
    2020: "robustness_training_only",
    2021: "rolling_oot",
    2022: "validation",
    2023: "rolling_oot",
    2024: "final_locked_test",
}


def _read_npi_lines(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def positive_path(year: int) -> Path:
    return LABEL_DIR / f"C{year}_primary_positives_option2.txt"


def washout_path(year: int) -> Path:
    return LABEL_DIR / f"C{year}_washout_ineligible_option2.txt"


def load_npi_set(year: int) -> set[str]:
    return set(_read_npi_lines(PUF_NPI_FILES[year]))


def load_positives(year: int) -> list[str]:
    path = positive_path(year)
    digest = sha256_file(path)
    if digest.get("sha256") != EXPECTED_LABEL_SHA256[year]:
        raise RuntimeError(
            f"EXPERIMENT_2_INVALID — label hash mismatch C{year}: {digest}"
        )
    return _read_npi_lines(path)


def load_washout(year: int) -> set[str]:
    return set(_read_npi_lines(washout_path(year)))


def build_cohort(year: int) -> dict:
    puf = load_npi_set(year)
    wash = load_washout(year)
    pos = load_positives(year)
    pos_set = set(pos)
    if pos_set & wash:
        raise RuntimeError(
            f"EXPERIMENT_2_INVALID — positive in washout C{year}: {sorted(pos_set & wash)}"
        )
    missing_pos = pos_set - puf
    if missing_pos:
        raise RuntimeError(
            f"EXPERIMENT_2_INVALID — positive not in PUF C{year}: {sorted(missing_pos)}"
        )
    extra_wash = wash - puf
    if extra_wash:
        raise RuntimeError(
            f"EXPERIMENT_2_INVALID — washout NPI not in PUF C{year}: {len(extra_wash)}"
        )
    eligible = sorted(puf - wash)
    y_map = {npi: 1 if npi in pos_set else 0 for npi in eligible}
    expected = EXPECTED_COUNTS[year]
    n_pos = int(sum(y_map.values()))
    if len(puf) != expected["n_puf"]:
        raise RuntimeError(f"PUF n mismatch C{year}: {len(puf)} != {expected['n_puf']}")
    if len(wash) != expected["n_dropped"]:
        raise RuntimeError(
            f"washout n mismatch C{year}: {len(wash)} != {expected['n_dropped']}"
        )
    if len(eligible) != expected["n_eligible"]:
        raise RuntimeError(
            f"eligible n mismatch C{year}: {len(eligible)} != {expected['n_eligible']}"
        )
    if n_pos != expected["n_positive"]:
        raise RuntimeError(
            f"positive n mismatch C{year}: {n_pos} != {expected['n_positive']}"
        )
    return {
        "cohort_id": f"C{year}",
        "feature_year": year,
        "outcome_year": year + 1,
        "n_puf": len(puf),
        "n_dropped": len(wash),
        "n_eligible": len(eligible),
        "n_positive": n_pos,
        "n_negative": len(eligible) - n_pos,
        "prevalence": n_pos / len(eligible),
        "source_grade": SOURCE_GRADE[year],
        "months_recovered": 12,
        "washout_rule": "option2_observed_history_permanent",
        "left_censoring": "A_or_D_not_proven_A",
        "role": COHORT_ROLE[year],
        "eligible_npis": eligible,
        "positives": pos,
        "y": y_map,
        "eligible_npi_sha256": hash_id_list(eligible),
        "positive_npi_sha256": sha256_file(positive_path(year))["sha256"],
        "puf_npi_sha256": sha256_file(PUF_NPI_FILES[year])["sha256"],
        "event_source": "monthly_exclusion_event_history",
        "survivor_leie_excldate_filter_used_as_event_census": False,
    }


def cohort_frame(year: int, feature_df: pd.DataFrame) -> pd.DataFrame:
    info = build_cohort(year)
    feat = feature_df.copy()
    if "Rndrng_NPI" in feat.columns:
        feat["Rndrng_NPI"] = feat["Rndrng_NPI"].astype(str).str.strip().str.zfill(10)
        feat = feat.set_index("Rndrng_NPI", drop=False)
    missing = [n for n in info["eligible_npis"] if n not in feat.index]
    if missing:
        raise RuntimeError(
            f"EXPERIMENT_2_INVALID — {len(missing)} eligible NPIs missing features C{year}"
        )
    aligned = feat.loc[info["eligible_npis"]].copy()
    aligned["y"] = np.array([info["y"][n] for n in info["eligible_npis"]], dtype=np.int8)
    aligned["feature_year"] = year
    return aligned


def assert_no_survivor_event_source(cohort_info: dict) -> None:
    if cohort_info.get("survivor_leie_excldate_filter_used_as_event_census"):
        raise RuntimeError("EXPERIMENT_2_INVALID — SURVIVOR LABEL CONTAMINATION")
    if cohort_info.get("event_source") != "monthly_exclusion_event_history":
        raise RuntimeError("EXPERIMENT_2_INVALID — SURVIVOR LABEL CONTAMINATION")


def load_label_manifest() -> dict:
    return json.loads(LABEL_MANIFEST_PATH.read_text(encoding="utf-8"))
