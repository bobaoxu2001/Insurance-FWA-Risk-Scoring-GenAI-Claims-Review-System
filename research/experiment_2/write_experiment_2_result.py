#!/usr/bin/env python3
"""Render docs/EXPERIMENT_2_RESULT.md from machine-readable outputs."""

from __future__ import annotations

import json
from pathlib import Path

EXP = Path(__file__).resolve().parent
REPO = EXP.parents[1]
RESULTS = json.loads((EXP / "results" / "experiment_2_results.json").read_text())


def fmt(x, nd=4):
    if x is None:
        return "NA"
    return f"{float(x):.{nd}f}"


def pct(x, nd=4):
    return f"{100.0 * float(x):.{nd}f}%"


def ci(pair, nd=4):
    return f"[{fmt(pair[0], nd)}, {fmt(pair[1], nd)}]"


FAMILY = {
    "M0": "none (prevalence)",
    "M1": "Tot_Mdcr_Pymt_Amt",
    "M2": "F0 volume",
    "M3": "F1 safe non-volume",
    "M4": "F2 = F0 ∪ F1",
    "M5": "F2 = F0 ∪ F1",
    "M6": "F2 = F0 ∪ F1",
}


def row_md(r, family=True):
    fam = FAMILY.get(r["model"], "")
    if family:
        return (
            f"| {r['model']} | {fam} | {r['n']:,} | {r['n_positive']} | "
            f"{pct(r['prevalence'])} | {fmt(r['auprc'],6)} | {ci(r['auprc_ci'],6)} | "
            f"{fmt(r['lift'],2)} | {ci(r['lift_ci'],2)} | {fmt(r['auroc'])} | {ci(r['auroc_ci'])} |"
        )
    return (
        f"| {r['model']} | {r.get('stage','')} | {fam} | {r['n']:,} | {r['n_positive']} | "
        f"{pct(r['prevalence'])} | {fmt(r['auprc'],6)} | {ci(r['auprc_ci'],6)} | "
        f"{fmt(r['lift'],2)} | {ci(r['lift_ci'],2)} | {fmt(r['auroc'])} | {ci(r['auroc_ci'])} |"
    )


def find(rows, model):
    return next(r for r in rows if r["model"] == model)


def main() -> None:
    final = RESULTS["final"]["metrics"]
    pooled = RESULTS["pooled"]["models"]
    rolling = RESULTS["r1"]["metrics"] + RESULTS["validation"]["metrics"] + RESULTS["r3"]["metrics"]
    m5f = find(final, "M5")
    m5p = find(pooled, "M5")
    best = max(final, key=lambda r: r["auprc"])
    gate = RESULTS["gate_C"]["gate_C"]
    if gate == "PASS_FOR_RELIABILITY_AUDIT_NARRATIVE":
        gate_print = "PASS"
        allowed = (
            "Aggregate provider signals that nearly saturate the PotentialFraud benchmark "
            "show weak discrimination for the independently sourced future-exclusion proxy "
            "under strict temporal validation."
        )
        survive = "NO"
        decision = "PROCEED TO PAPER AUDIT"
    elif gate == "PARTIAL":
        gate_print = "PARTIAL"
        allowed = (
            "Benchmark-scale discrimination does not carry over at comparable strength "
            "to the future-exclusion proxy, although some aggregate provider signal persists."
        )
        survive = "PARTIALLY"
        decision = "PROCEED TO PAPER AUDIT"
    elif gate == "FAIL_EXTERNAL_VALIDITY_STRONG":
        gate_print = "FAIL"
        allowed = (
            "Aggregate provider signals retain substantial discrimination for future "
            "exclusion events across temporal cohorts, weakening the strongest "
            "benchmark-validity critique."
        )
        survive = "YES"
        decision = "PROCEED TO PAPER AUDIT"
    else:
        gate_print = "INCONCLUSIVE"
        allowed = (
            "The temporal external-validity contrast is inconclusive under the frozen "
            "power / interval rules; the paper remains a benchmark / provenance audit "
            "unless pooled OOT is treated as the Gate C basis as pre-registered."
        )
        survive = "NOT COMPARABLE"
        decision = "NARROW PAPER"

    m2f, m3f, m4f = find(final, "M2"), find(final, "M3"), find(final, "M4")
    h2_vol = (m2f["auroc"] / m4f["auroc"] >= 0.95) or ((m4f["auroc"] - m2f["auroc"]) <= 0.030)
    h2_safe = (m4f["auroc"] - m3f["auroc"]) >= 0.050
    h2_inc = (m4f["auroc"] - m2f["auroc"]) >= 0.020
    if m3f["auroc"] > m2f["auroc"] and not h2_vol:
        fam = (
            "Safe non-volume (F1) ranks above provider-scale (F0) on the final test; "
            "combining them does not restore a volume-dominated ranking."
        )
    elif h2_inc:
        fam = "Combining F0 and F1 improves ranking over volume alone on the final test."
    elif m3f["auroc"] > m2f["auroc"]:
        fam = "Safe non-volume features rank at least as well as volume on the final test."
    else:
        fam = "Provider-scale (F0) remains the stronger external family relative to F1 on the final test."
    fam += (
        f" Frozen H2-VOL={'supported' if h2_vol else 'not supported'}; "
        f"H2-SAFE={'supported' if h2_safe else 'not supported'}; "
        f"H2-INC={'supported' if h2_inc else 'not supported'}."
    )

    md = f"""# Experiment 2 — Temporal External-Validity Result

**Status:** COMPLETE
**Gate A:** PASS
**Gate B1:** PARTIAL
**Gate C0:** C0_PASS_MULTIYEAR
**Amendment 01:** ADOPTED
**Old survivor labels:** SUPERSEDED
**Gate C:** {gate_print}

**External outcome:** new qualifying OIG exclusion in calendar year *t*+1 (PRIMARY reason codes)
**LEIE role:** PROXY
**Final test:** C2024 — 2024 → 2025
**Final-test N:** {m5f['n']:,}
**Final-test positives:** {m5f['n_positive']}
**Final-test prevalence:** {pct(m5f['prevalence'])}

**Primary metric:** AUPRC

**Best final-test AUPRC:** {best['model']} {fmt(best['auprc'],6)}
**Best final-test lift:** {best['model']} {fmt(best['lift'],2)}
**Best final-test AUROC:** {max(final, key=lambda r: r['auroc'])['model']} {fmt(max(final, key=lambda r: r['auroc'])['auroc'])}

**Frozen RF final-test AUPRC:** {fmt(m5f['auprc'],6)}
**Frozen RF final-test lift:** {fmt(m5f['lift'],2)}
**Frozen RF final-test AUROC:** {fmt(m5f['auroc'])}
**Frozen RF AUROC 95% CI:** {ci(m5f['auroc_ci'])}
**Frozen RF lift 95% CI:** {ci(m5f['lift_ci'],2)}

**Pooled OOT positives:** {m5p['n_positive']}
**Pooled OOT RF AUPRC:** {fmt(m5p['auprc'],6)}
**Pooled OOT RF lift:** {fmt(m5p['lift'],2)}
**Pooled OOT RF AUROC:** {fmt(m5p['auroc'])}

**Final-test integrity:** {RESULTS['final_test_integrity']}

**Primary conclusion:** {allowed}

---

## 1. Provenance and protocol integrity

- Original `docs/EXPERIMENT_2_SCOPE.md` and `docs/EXPERIMENT_2_PROTOCOL.yaml` were not overwritten.
- Amendment 01 is ADOPTED. Binding labels are monthly exclusion-event reconstructions.
- Final pre-run freeze: `docs/EXPERIMENT_2_PRE_RUN_FREEZE.md`.
- Experiments 0 and 1 result files were not modified.
- Feature-dictionary SHA-256: `{RESULTS['feature_dictionary_sha256']}`.
- Model-selection lock SHA-256: `{RESULTS['lock_sha256']}`.
- `FINAL_TEST_OPENED_AT`: {RESULTS['FINAL_TEST_OPENED_AT']}.
- C2024 was not used in model selection: `{RESULTS['c2024_used_in_model_selection']}`.
- Environment: CPython / sklearn from `research/experiment_0/.venv` (sklearn 1.9.0).

## 2. Amendment 01 label reconstruction

Survivor-biased current-LEIE `EXCLDATE` filtering was not used as the event census.

Binding Option-2 PRIMARY positives: C2018=34, C2019=23, C2020=14, C2021=24, C2022=31, C2023=29, C2024=23.

Washout: observed-history permanent ineligibility. Left censoring: no observed prior ≠ never excluded.

## 3. Cohort characteristics

| Cohort | Feature → outcome | Eligible N | Pos | Prevalence | Grade | Role |
|---|---|---:|---:|---:|---|---|
| C2018 | 2018 → 2019 | 1,121,436 | 34 | 0.00303% | B | train origin |
| C2019 | 2019 → 2020 | 1,155,848 | 23 | 0.00199% | B | train / inner val |
| C2020 | 2020 → 2021 | 1,161,520 | 14 | 0.00121% | B | robustness only |
| C2021 | 2021 → 2022 | 1,198,736 | 24 | 0.00200% | B | rolling OOT |
| C2022 | 2022 → 2023 | 1,230,264 | 31 | 0.00252% | B | validation |
| C2023 | 2023 → 2024 | 1,259,317 | 29 | 0.00230% | B | rolling OOT |
| C2024 | 2024 → 2025 | 1,296,703 | 23 | 0.00177% | A+B | final test |

## 4. Model definitions

M0 prevalence; M1 raw `Tot_Mdcr_Pymt_Amt`; M2/M3/M4/M6 L2 logistic on F0/F1/F2/F2 with C ∈ {{0.01, 0.1, 1, 10}}; M5 RF n_estimators=200, max_depth=12, class_weight=balanced, random_state=42.

Selected C (R1, on C2019): {json.dumps(RESULTS['r1']['selected_C'])}.
Selected C (VALIDATION, locked for R3/FINAL): {json.dumps(RESULTS['validation']['selected_C'])}.

## 5. Rolling-origin training design

| Stage | Fit years | Score | Role |
|---|---|---|---|
| R1 | 2018 | 2021 | rolling OOT; C from C2019 |
| VALIDATION | 2018, 2019, 2021 | 2022 | validation; C locked here |
| R3 | 2018, 2019, 2021, 2022 | 2023 | rolling OOT; C locked |
| FINAL | 2018, 2019, 2021, 2022, 2023 | 2024 | locked final test |

No random split. C2020 excluded from the primary path.

## 6. Rolling OOT results

| Model | Stage | Feature family | N | Positives | Prevalence | AUPRC | AUPRC 95% CI | Lift | Lift 95% CI | AUROC | AUROC 95% CI |
|---|---|---|---:|---:|---:|---:|---|---:|---|---:|---|
"""
    for r in rolling:
        md += row_md(r, family=False) + "\n"

    md += """
C2021 and C2023 are confirmatory rolling checks. C2022 is validation (M6-family C was selected on this year).

## 7. Pooled OOT results

Concatenated rolling-origin scores for C2021+C2022+C2023+C2024 (not a random pool; not a macro-average).

| Model | Feature family | N | Positives | Prevalence | AUPRC | AUPRC 95% CI | Lift | Lift 95% CI | AUROC | AUROC 95% CI |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---|
"""
    for r in pooled:
        md += row_md(r) + "\n"

    md += f"""
## 8. Locked C2024 final-test results

Seal opened at {RESULTS['FINAL_TEST_OPENED_AT']}. No post-test retune.

| Model | Feature family | N | Positives | Prevalence | AUPRC | AUPRC 95% CI | Lift | Lift 95% CI | AUROC | AUROC 95% CI |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---|
"""
    for r in final:
        md += row_md(r) + "\n"

    md += f"""
## 9. M0–M6 comparison

Best final-test AUPRC is **{best['model']}**. Frozen RF (M5) final-test AUROC is {fmt(m5f['auroc'])} with lift {fmt(m5f['lift'],2)}.

## 10. F0 / F1 / F2 external comparison

Final-test AUROC: M2 (F0) {fmt(m2f['auroc'])}; M3 (F1) {fmt(m3f['auroc'])}; M4 (F2) {fmt(m4f['auroc'])}.

{fam}

This is a different label from Experiment 1. Ranking resemblance is descriptive only.

## 11. Gate C calculation

C2024 M5 AUROC \(A_E\) = {fmt(m5f['auroc'])}, 95% CI {ci(m5f['auroc_ci'])}.
C2024 M5 AUPRC lift \(L_E\) = {fmt(m5f['lift'],2)}, 95% CI {ci(m5f['lift_ci'],2)}.
C2024 retention class: {RESULTS['gate_C']['c2024_retention']}.
Pooled OOT M5 AUROC = {fmt(m5p['auroc'])}, lift = {fmt(m5p['lift'],2)}, class {RESULTS['gate_C']['pooled_retention']}.
C2024 positives = {m5f['n_positive']} (≥20). Pooled positives = {m5p['n_positive']} (≥50).
AUROC CI span of both <0.65 and ≥0.80: {RESULTS['gate_C']['inconclusive_auroc_span']}.

**Gate C = {gate_print}** (internal code `{gate}`). Basis: {RESULTS['gate_C']['basis']}.

## 12. Benchmark-vs-external interpretation

Experiment 1 F0/F1/F2 AUROCs were 0.9245 / 0.9437 / 0.9483 on the undocumented PotentialFraud flag. The LEIE target is a different estimand. Lower external AUROC is not a paired generalization gap on the same task.

> We test whether the aggregate provider signals that nearly saturate the undocumented PotentialFraud benchmark retain discrimination for an independently sourced future-exclusion proxy task.

## 13. Outcome-versioning secondary finding

Current-LEIE retrospective `EXCLDATE` filtering misses a non-trivial share of reconstructed monthly exclusion events (audit: about 2–16% depending on year). This is a pre-modeling measurement. Status: **SECONDARY**. See `research/experiment_2/results/outcome_versioning_results.csv`.

## 14. Sensitivity analyses

C2020-added final-test training was predeclared. It does **not** replace Gate C or the primary C2024 table. Results (if present) are in `research/experiment_2/results/sensitivity_c2020_final_test.csv` and are labeled SENSITIVITY.

No unregistered sensitivities were run. Reason-code expansions were not executed in this run.

## 15. Limitations

- LEIE NPI missingness ~89.7%; most exclusions never enter the Part B rendering PUF.
- Pre-2018 exclusion/reinstatement history is left-censored.
- 2018–2024 official-domain REIN files were not ingested.
- PUF files are R25/R26 reissues; publication lag is disclosed.
- C2024 has only 23 positives; intervals are wide.
- Grade B Internet Archive captures are not a live OIG historical archive.
- C2022 M6-family scores are validation-tainted because C was selected on C2022.

## 16. Allowed claims

{allowed}

## 17. Forbidden claims

- PotentialFraud was generated from reimbursement.
- LEIE is fraud ground truth.
- All public insurance-fraud benchmarks are invalid.
- Provider volume causes exclusion.
- External AUROC measures identical-task generalization.
- Internet Archive Grade B sources equal a live official historical archive.
- Absence of an observed prior exclusion means never previously excluded.
- The study has full pre-2018 washout.

## 18. Exact reproducibility command

From repository root, after official PUF CSVs are present under `research/experiment_2/raw/puf/` (or re-download via the extractor):

```
research/experiment_0/.venv/bin/python -m pytest -q research/experiment_2/tests
research/experiment_0/.venv/bin/python research/experiment_2/extract_puf_features.py 2018 2019 2020 2021 2022 2023 2024
research/experiment_0/.venv/bin/python research/experiment_2/run_experiment_2.py
research/experiment_0/.venv/bin/python research/experiment_2/write_experiment_2_result.py
```

## 19. Created files

```
research/experiment_2/run_experiment_2.py
research/experiment_2/models.py
research/experiment_2/features.py
research/experiment_2/cohorts.py
research/experiment_2/metrics.py
research/experiment_2/bootstrap.py
research/experiment_2/preprocess.py
research/experiment_2/gate.py
research/experiment_2/extract_puf_features.py
research/experiment_2/config/experiment_2.yaml
research/experiment_2/tests/test_experiment_2.py
research/experiment_2/results/rolling_oot_results.csv
research/experiment_2/results/final_test_results.csv
research/experiment_2/results/pooled_oot_results.csv
research/experiment_2/results/experiment_2_results.json
research/experiment_2/results/bootstrap_results.json
research/experiment_2/results/outcome_versioning_results.csv
research/experiment_2/manifests/pre_execution_manifest.json
research/experiment_2/manifests/model_selection_lock.json
research/experiment_2/manifests/final_run_manifest.json
docs/EXPERIMENT_2_RESULT.md
```

## 20. Git / source integrity

Recorded in `research/experiment_2/manifests/final_run_manifest.json`. Production `src/` and Experiments 0/1 were not edited. Raw OIG monthly files and the current LEIE snapshot were not modified. Official PUF CSVs were downloaded to `research/experiment_2/raw/puf/` and SHA-256-verified against the frozen catalog hashes.

---

*End of Experiment 2 record. Do not train new model families. Independently audit before any paper claim ledger freeze.*
"""
    out = REPO / "docs" / "EXPERIMENT_2_RESULT.md"
    out.write_text(md, encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
