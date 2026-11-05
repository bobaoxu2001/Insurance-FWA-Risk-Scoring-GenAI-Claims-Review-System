"""Frozen Experiment 1 feature families.

Lists are copied from docs/EXPERIMENT_1_PROTOCOL.yaml.
Do not edit after execution begins.
"""

from __future__ import annotations

import hashlib
import json

F0_VOLUME_ONLY: list[str] = [
    "inpatient_claim_count",
    "outpatient_claim_count",
    "total_claims",
    "unique_beneficiaries",
    "unique_attending_physicians",
    "unique_operating_physicians",
    "unique_other_physicians",
    "total_inpatient_reimbursed",
    "total_outpatient_reimbursed",
    "total_reimbursed",
    "total_ip_deductible",
    "total_op_deductible",
    "total_deductible_amount",
]

F1_NON_VOLUME_SAFE: list[str] = [
    "inpatient_ratio",
    "claim_frequency_per_beneficiary",
    "avg_ip_reimbursed_per_claim",
    "avg_op_reimbursed_per_claim",
    "avg_reimbursed_per_claim",
    "reimbursement_per_beneficiary",
    "inpatient_reimbursement_share",
    "avg_chronic_conditions",
    "avg_admission_duration",
    "max_admission_duration",
    "diagnosis_code_diversity",
    "procedure_code_diversity",
]

F2_LEAK_FREE_ALL: list[str] = [
    "inpatient_claim_count",
    "outpatient_claim_count",
    "total_claims",
    "unique_beneficiaries",
    "unique_attending_physicians",
    "unique_operating_physicians",
    "unique_other_physicians",
    "total_inpatient_reimbursed",
    "total_outpatient_reimbursed",
    "total_reimbursed",
    "total_ip_deductible",
    "total_op_deductible",
    "total_deductible_amount",
    "inpatient_ratio",
    "claim_frequency_per_beneficiary",
    "avg_ip_reimbursed_per_claim",
    "avg_op_reimbursed_per_claim",
    "avg_reimbursed_per_claim",
    "reimbursement_per_beneficiary",
    "inpatient_reimbursement_share",
    "avg_chronic_conditions",
    "avg_admission_duration",
    "max_admission_duration",
    "diagnosis_code_diversity",
    "procedure_code_diversity",
]

F3_CURRENT_FULL: list[str] = [
    "inpatient_claim_count",
    "outpatient_claim_count",
    "total_claims",
    "inpatient_ratio",
    "unique_beneficiaries",
    "claim_frequency_per_beneficiary",
    "unique_attending_physicians",
    "unique_operating_physicians",
    "unique_other_physicians",
    "total_inpatient_reimbursed",
    "avg_ip_reimbursed_per_claim",
    "total_outpatient_reimbursed",
    "avg_op_reimbursed_per_claim",
    "total_ip_deductible",
    "total_op_deductible",
    "total_reimbursed",
    "total_deductible_amount",
    "inpatient_reimbursement_share",
    "avg_chronic_conditions",
    "avg_admission_duration",
    "max_admission_duration",
    "diagnosis_code_diversity",
    "procedure_code_diversity",
    "provider_volume_percentile",
    "avg_reimbursed_per_claim",
    "reimbursement_outlier_score",
    "reimbursement_per_beneficiary",
    "beneficiary_sharing_rate",
    "avg_co_provider_count",
    "physician_sharing_rate",
    "provider_clustering_coefficient",
    "provider_pagerank",
]

EXPECTED_COUNTS = {"F0": 13, "F1": 12, "F2": 25, "F3": 32}
EXPECTED_TEST_PROVIDER_SHA256 = (
    "fd4c069686ea05cdf6ec70bdd49c4c42966aa4c12721dfa735f6aa4728abcc30"
)
EXPECTED_TRAIN_PROVIDER_SHA256 = (
    "df1818c87f493e585aaca7026450e53c469b83f821964ab75618ac2eb3283908"
)
EXPECTED_DATASET_SHA256 = (
    "302c9bad44399391fee3058cb307ff6a8d766b0440ea1f8bf68b96d84ea887dd"
)
EXPERIMENT_0_F3_AUROC = 0.9501
F3_REPRO_TOL = 0.010


def hash_feature_list(cols: list[str]) -> str:
    payload = json.dumps(cols, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_feature_sets() -> dict:
    f0, f1, f2, f3 = (
        list(F0_VOLUME_ONLY),
        list(F1_NON_VOLUME_SAFE),
        list(F2_LEAK_FREE_ALL),
        list(F3_CURRENT_FULL),
    )
    errors: list[str] = []
    if len(f0) != EXPECTED_COUNTS["F0"]:
        errors.append(f"F0 count {len(f0)} != 13")
    if len(f1) != EXPECTED_COUNTS["F1"]:
        errors.append(f"F1 count {len(f1)} != 12")
    if len(f2) != EXPECTED_COUNTS["F2"]:
        errors.append(f"F2 count {len(f2)} != 25")
    if len(f3) != EXPECTED_COUNTS["F3"]:
        errors.append(f"F3 count {len(f3)} != 32")
    if set(f0) & set(f1):
        errors.append(f"F0 ∩ F1 nonempty: {sorted(set(f0) & set(f1))}")
    if set(f2) != set(f0) | set(f1):
        errors.append("F2 is not set-equal to F0 ∪ F1")
    if f2 != f0 + f1:
        errors.append("F2 ordered list is not F0 then F1")
    return {
        "ok": not errors,
        "errors": errors,
        "hashes": {
            "F0": hash_feature_list(f0),
            "F1": hash_feature_list(f1),
            "F2": hash_feature_list(f2),
            "F3": hash_feature_list(f3),
        },
        "counts": {"F0": len(f0), "F1": len(f1), "F2": len(f2), "F3": len(f3)},
    }
