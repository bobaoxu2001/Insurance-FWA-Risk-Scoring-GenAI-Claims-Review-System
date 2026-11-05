"""Frozen EXTERNAL_F0 / F1 / F2 reconstruction. Row-local only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from hashutil import EXP_DIR, REPO_ROOT, sha256_json

FEATURE_MANIFEST_PATH = EXP_DIR / "manifests" / "final_feature_manifest.json"
EXPECTED_DICTIONARY_SHA256 = "8294c7ed7e3c6cd39bfcdcae7ab9974599da0b6e27cdfc5369e535378e72c00c"

F0 = [
    "Tot_HCPCS_Cds",
    "Tot_Benes",
    "Tot_Srvcs",
    "Tot_Sbmtd_Chrg",
    "Tot_Mdcr_Alowd_Amt",
    "Tot_Mdcr_Pymt_Amt",
    "Tot_Mdcr_Stdzd_Amt",
]
F1 = [
    "pymt_per_bene",
    "svcs_per_bene",
    "hcpcs_per_bene",
    "alwd_to_sbmtd",
    "pymt_per_srvc",
    "drug_pymt_share",
    "dual_share",
    "Bene_Avg_Age",
    "Bene_Avg_Risk_Scre",
    "avg_cc_pct",
    "entity_individual",
]
F2 = F0 + F1

CC_COLS = [
    "Bene_CC_BH_ADHD_OthCD_V1_Pct",
    "Bene_CC_BH_Alcohol_Drug_V1_Pct",
    "Bene_CC_BH_Tobacco_V1_Pct",
    "Bene_CC_BH_Alz_NonAlzdem_V2_Pct",
    "Bene_CC_BH_Anxiety_V1_Pct",
    "Bene_CC_BH_Bipolar_V1_Pct",
    "Bene_CC_BH_Mood_V2_Pct",
    "Bene_CC_BH_Depress_V1_Pct",
    "Bene_CC_BH_PD_V1_Pct",
    "Bene_CC_BH_PTSD_V1_Pct",
    "Bene_CC_BH_Schizo_OthPsy_V1_Pct",
    "Bene_CC_PH_Asthma_V2_Pct",
    "Bene_CC_PH_Afib_V2_Pct",
    "Bene_CC_PH_Cancer6_V2_Pct",
    "Bene_CC_PH_CKD_V2_Pct",
    "Bene_CC_PH_COPD_V2_Pct",
    "Bene_CC_PH_Diabetes_V2_Pct",
    "Bene_CC_PH_HF_NonIHD_V2_Pct",
    "Bene_CC_PH_Hyperlipidemia_V2_Pct",
    "Bene_CC_PH_Hypertension_V2_Pct",
    "Bene_CC_PH_IschemicHeart_V2_Pct",
    "Bene_CC_PH_Osteoporosis_V2_Pct",
    "Bene_CC_PH_Parkinson_V2_Pct",
    "Bene_CC_PH_Arthritis_V2_Pct",
    "Bene_CC_PH_Stroke_TIA_V2_Pct",
]

SOURCE_COLS = (
    ["Rndrng_NPI", "Rndrng_Prvdr_Ent_Cd"]
    + F0
    + ["Drug_Mdcr_Pymt_Amt", "Bene_Dual_Cnt", "Bene_Ndual_Cnt", "Bene_Avg_Age", "Bene_Avg_Risk_Scre"]
    + CC_COLS
)

MODEL_FEATURES = {
    "M0": [],
    "M1": ["Tot_Mdcr_Pymt_Amt"],
    "M2": list(F0),
    "M3": list(F1),
    "M4": list(F2),
    "M5": list(F2),
    "M6": list(F2),
}


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    num_f = pd.to_numeric(num, errors="coerce")
    den_f = pd.to_numeric(den, errors="coerce")
    out = num_f / den_f
    out = out.mask(den_f == 0)
    return out


def load_feature_manifest() -> dict:
    return json.loads(FEATURE_MANIFEST_PATH.read_text(encoding="utf-8"))


def dictionary_object_for_hash(manifest: dict) -> dict:
    return {
        "EXTERNAL_F0_VOLUME": manifest["EXTERNAL_F0_VOLUME"],
        "EXTERNAL_F1_SAFE_NON_VOLUME": manifest["EXTERNAL_F1_SAFE_NON_VOLUME"],
        "EXTERNAL_F2_LEAK_FREE_ALL": manifest["EXTERNAL_F2_LEAK_FREE_ALL"],
        "rules": manifest["rules"],
    }


def validate_feature_freeze() -> dict:
    errors = []
    if len(F0) != 7:
        errors.append(f"F0 count {len(F0)} != 7")
    if len(F1) != 11:
        errors.append(f"F1 count {len(F1)} != 11")
    if len(F2) != 18:
        errors.append(f"F2 count {len(F2)} != 18")
    if set(F0) & set(F1):
        errors.append("F0 ∩ F1 is not empty")
    if F2 != F0 + F1:
        errors.append("F2 is not F0 ∪ F1 in frozen order")
    man = load_feature_manifest()
    if man["EXTERNAL_F0_VOLUME"]["ordered_names"] != F0:
        errors.append("F0 names != final feature manifest")
    if man["EXTERNAL_F1_SAFE_NON_VOLUME"]["ordered_names"] != F1:
        errors.append("F1 names != final feature manifest")
    if man["EXTERNAL_F2_LEAK_FREE_ALL"]["ordered_names"] != F2:
        errors.append("F2 names != final feature manifest")
    digest = sha256_json(dictionary_object_for_hash(man))
    if digest != EXPECTED_DICTIONARY_SHA256:
        errors.append(
            f"feature dictionary sha256 {digest} != {EXPECTED_DICTIONARY_SHA256}"
        )
    if man.get("dictionary_sha256") != EXPECTED_DICTIONARY_SHA256:
        errors.append("manifest dictionary_sha256 field mismatch")
    return {
        "ok": not errors,
        "errors": errors,
        "dictionary_sha256": digest,
        "F0": F0,
        "F1": F1,
        "F2": F2,
    }


def coerce_numeric(s: pd.Series) -> pd.Series:
    if s.dtype == object or str(s.dtype).startswith("string"):
        cleaned = s.astype(str).str.strip().replace(
            {"": np.nan, "*": np.nan, "nan": np.nan, "None": np.nan, "NaN": np.nan}
        )
        return pd.to_numeric(cleaned, errors="coerce")
    return pd.to_numeric(s, errors="coerce")


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in F0 + [
        "Drug_Mdcr_Pymt_Amt",
        "Bene_Dual_Cnt",
        "Bene_Ndual_Cnt",
        "Bene_Avg_Age",
        "Bene_Avg_Risk_Scre",
    ] + [c for c in CC_COLS if c in out.columns]:
        if col in out.columns:
            out[col] = coerce_numeric(out[col])
    out["pymt_per_bene"] = _safe_div(out["Tot_Mdcr_Pymt_Amt"], out["Tot_Benes"])
    out["svcs_per_bene"] = _safe_div(out["Tot_Srvcs"], out["Tot_Benes"])
    out["hcpcs_per_bene"] = _safe_div(out["Tot_HCPCS_Cds"], out["Tot_Benes"])
    out["alwd_to_sbmtd"] = _safe_div(out["Tot_Mdcr_Alowd_Amt"], out["Tot_Sbmtd_Chrg"])
    out["pymt_per_srvc"] = _safe_div(out["Tot_Mdcr_Pymt_Amt"], out["Tot_Srvcs"])
    out["drug_pymt_share"] = _safe_div(out["Drug_Mdcr_Pymt_Amt"], out["Tot_Mdcr_Pymt_Amt"])
    dual = coerce_numeric(out["Bene_Dual_Cnt"]) if "Bene_Dual_Cnt" in out.columns else np.nan
    ndual = coerce_numeric(out["Bene_Ndual_Cnt"]) if "Bene_Ndual_Cnt" in out.columns else np.nan
    out["dual_share"] = _safe_div(dual, dual + ndual)
    cc = out[[c for c in CC_COLS if c in out.columns]].apply(coerce_numeric)
    out["avg_cc_pct"] = cc.mean(axis=1, skipna=True)
    ent = out["Rndrng_Prvdr_Ent_Cd"].astype(str).str.strip()
    out["entity_individual"] = (ent == "I").astype(np.int8)
    return out


def year_feature_path(year: int) -> Path:
    return EXP_DIR / "derived" / "features" / f"puf_{year}_f0f1.pkl"


def save_year_features(year: int, df: pd.DataFrame, meta: dict) -> Path:
    path = year_feature_path(year)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"year": year, "frame": df, "meta": meta}
    pd.to_pickle(payload, path)
    return path


def load_year_features(year: int) -> pd.DataFrame:
    path = year_feature_path(year)
    if not path.exists():
        raise FileNotFoundError(f"missing year feature table: {path}")
    payload = pd.read_pickle(path)
    if isinstance(payload, dict) and "frame" in payload:
        return payload["frame"]
    return payload
