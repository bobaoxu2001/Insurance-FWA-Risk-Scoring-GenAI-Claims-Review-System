"""Frozen Gate C and §18.1 retention labels."""

from __future__ import annotations


def retention_label(auroc: float, lift: float, lift_ci: list, auroc_ci: list | None = None) -> str:
    if auroc_ci is not None and auroc_ci[0] is not None and auroc_ci[1] is not None:
        if auroc_ci[0] < 0.65 and auroc_ci[1] >= 0.80:
            return "INCONCLUSIVE"
    lift_lo, lift_hi = lift_ci
    weak = (auroc < 0.65) or (lift_hi is not None and lift_hi <= 2)
    strong = (auroc >= 0.80) and (lift_lo is not None and lift_lo > 5)
    if strong:
        return "STRONG"
    if weak:
        return "WEAK"
    partial_shape = (0.65 <= auroc < 0.80) or (auroc >= 0.80 and (lift_lo is None or lift_lo <= 5))
    if partial_shape and lift > 2:
        return "PARTIAL"
    return "PARTIAL"


def score_gate_c(
    c2024_pos: int,
    pooled_pos: int,
    a_e: float,
    a_e_ci: list,
    lift: float,
    lift_ci: list,
    pooled_auroc: float | None,
    pooled_auroc_ci: list | None,
    pooled_lift: float | None,
    pooled_lift_ci: list | None,
) -> dict:
    inconclusive_counts = c2024_pos < 20 or pooled_pos < 50
    inconclusive_span = (
        a_e_ci[0] is not None
        and a_e_ci[1] is not None
        and a_e_ci[0] < 0.65
        and a_e_ci[1] >= 0.80
    )
    c2024_ret = retention_label(a_e, lift, lift_ci, a_e_ci)
    pooled_ret = None
    if pooled_auroc is not None and pooled_lift is not None and pooled_lift_ci is not None:
        pooled_ret = retention_label(pooled_auroc, pooled_lift, pooled_lift_ci, pooled_auroc_ci)

    if inconclusive_counts:
        return {
            "gate_C": "INCONCLUSIVE",
            "c2024_retention": c2024_ret,
            "pooled_retention": pooled_ret,
            "basis": "count_floor_C2024_lt_20_or_pooled_lt_50",
            "inconclusive_counts": True,
            "inconclusive_auroc_span": inconclusive_span,
        }

    if inconclusive_span or c2024_ret == "INCONCLUSIVE":
        if pooled_ret == "WEAK":
            gate = "PASS_FOR_RELIABILITY_AUDIT_NARRATIVE"
            basis = "pooled_OOT_because_C2024_INCONCLUSIVE"
        elif pooled_ret == "STRONG":
            gate = "FAIL_EXTERNAL_VALIDITY_STRONG"
            basis = "pooled_OOT_because_C2024_INCONCLUSIVE"
        elif pooled_ret == "PARTIAL":
            gate = "PARTIAL"
            basis = "pooled_OOT_because_C2024_INCONCLUSIVE"
        else:
            gate = "INCONCLUSIVE"
            basis = "C2024_AUROC_CI_spans_0.65_and_0.80"
        return {
            "gate_C": gate,
            "c2024_retention": "INCONCLUSIVE",
            "pooled_retention": pooled_ret,
            "basis": basis,
            "inconclusive_counts": False,
            "inconclusive_auroc_span": True,
        }

    if c2024_ret == "WEAK" and pooled_ret in {"WEAK", "INCONCLUSIVE", None}:
        gate = "PASS_FOR_RELIABILITY_AUDIT_NARRATIVE"
    elif c2024_ret == "STRONG" and pooled_ret in {"STRONG", "PARTIAL"}:
        gate = "FAIL_EXTERNAL_VALIDITY_STRONG"
    elif c2024_ret == "PARTIAL" or (
        (c2024_ret == "WEAK" and pooled_ret in {"PARTIAL", "STRONG"})
        or (c2024_ret == "STRONG" and pooled_ret == "WEAK")
    ):
        gate = "PARTIAL"
    else:
        gate = "PARTIAL"

    return {
        "gate_C": gate,
        "c2024_retention": c2024_ret,
        "pooled_retention": pooled_ret,
        "basis": "C2024_M5_with_pooled_companion",
        "inconclusive_counts": False,
        "inconclusive_auroc_span": False,
    }
