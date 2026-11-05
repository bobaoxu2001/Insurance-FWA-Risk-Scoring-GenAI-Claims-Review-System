# Experiment 2 Protocol Amendment 01 — Historical-label construction

**Amendment ID:** E2-A01  
**Date:** 2026-08-16  
**Status:** FORMALLY ADOPTED AND BINDING (final pre-run freeze, 2026-08-16); modeling still NOT STARTED  
**Amends:** `docs/EXPERIMENT_2_SCOPE.md`, `docs/EXPERIMENT_2_PROTOCOL.yaml`  
**Does not replace those files.** They remain the historical frozen-scope record.  
**Authority:** `docs/EXPERIMENT_2_LABEL_INTEGRITY_AUDIT.md`  
**Predictive results observed before this amendment?** No.  
**Predictive results observed before the final pre-run freeze?** No.

---

## What was wrong

The frozen Experiment 2 target was written as

> new qualifying exclusion during calendar year *t*+1.

The **implemented construction** was

> row exists on the May 2026 current LEIE with `EXCLDATE` in *t*+1.

HHS-OIG states that the downloadable LEIE is the set of exclusions **currently in effect** and that reinstated people **are removed**. Monthly official supplements older than the live archive (in this audit: before 2025) are deleted from oig.hhs.gov.

Therefore every 2018–2024 positive count in the frozen scope (31 / 19 / 14 / 21 / 31 / 27 / 22) was a **survivor-biased undercount**, not the intended event label.

## How it was discovered

The issue is stated on OIG’s own “LEIE Database & Supplement Downloads” page (quoted in the audit). It was treated in the frozen scope as a footnote rather than as a construction error. This amendment is the pre-modeling correction.

## What changed in the target

The **scientific target is unchanged**:

\(Y(i,t,12)=1\) if NPI *i* has a new PRIMARY-type exclusion with `EXCLDATE` in year *t*+1 and was not already excluded on 31 Dec *t*.

The **construction** changes:

| | Frozen (revoked) | Amendment 01 |
|---|---|---|
| Event source | Current `UPDATED.csv` filtered on `EXCLDATE` | Monthly **exclusion** supplements: live official 2025 files + verified Wayback captures of official `oig.hhs.gov` monthly CSVs for 2018–2024 |
| January 2025 | Current-LEIE survivors only | Wayback `2412EXCL.csv` (official URL capture 2026-02-04) ∪ official 2025 files |
| Washout | Current LEIE `EXCLDATE` ≤ 31 Dec *t* | Same, **plus** official 2025–2026 reinstatement rows with original `EXCLDATE` ≤ 31 Dec *t* when those files exist |
| 2024→2025 PRIMARY PUF-linked count | 22 | **23** |

Sensitivity targets, F0/F1/F2, M0–M6, rolling-origin logic, AUPRC primary, and Gate C numerical rules are **not** retuned. They were never shown predictive results.

## Cohorts removed

Removed as **confirmatory labels**:

- Every cohort whose *Y* was built only from current-LEIE `EXCLDATE` filtering (the entire previous 2018–2024 stack as constructed).

Those rows may appear in the paper only as a **label-audit contrast** (historical-event count vs surviving-current count), not as the Experiment 2 outcome.

## Cohorts that remain (reconstructed)

All are **VALID WITH LIMITATION** (Tier 3 archive provenance for pre-2025 months; 2025 is mostly Tier 2).

| Cohort | PRIMARY PUF-linked positives | Role |
|---|---:|---|
| 2018→2019 | 34 | Training origin |
| 2019→2020 | 23 | Training / rolling |
| 2020→2021 | 14 | Not standalone; COVID + underpowered |
| 2021→2022 | 24 | Rolling check |
| 2022→2023 | 31 | Validation |
| 2023→2024 | 29 | Rolling check |
| 2024→2025 | 23 | Final test |

2025→2026 is **not** added (no 2025 CMS by-Provider PUF).

## Why this is done before results

Changing the outcome after seeing AUROC would be outcome-dependent protocol shopping. The error is in **label provenance**, discovered from OIG documentation and confirmed by file comparison, with **no model trained**.

## Execution gate

M0–M6 may be trained only after this amendment is treated as the binding construction **and** after `docs/EXPERIMENT_2_PRE_RUN_FREEZE.md` records `READY_TO_TRAIN = YES`. This document does not itself run those models.

---

## Final pre-run freeze adoption (2026-08-16)

This amendment is **formally adopted**. It remains the binding label-construction correction. It does **not** replace `docs/EXPERIMENT_2_SCOPE.md` or `docs/EXPERIMENT_2_PROTOCOL.yaml`.

The final pre-run freeze (`docs/EXPERIMENT_2_PRE_RUN_FREEZE.md`) independently recomputed the reconstructed monthly-event PRIMARY PUF-linked counts and **confirmed** 34 / 23 / 14 / 24 / 31 / 29 / 23. Those integers remain the binding event counts.

The freeze **does not change** the scientific target, PRIMARY reason codes, F0/F1/F2, M0–M6 families, AUPRC primary metric, or Gate C numerical thresholds.

The freeze **does specify** three items this amendment left incomplete:

1. **Washout / eligibility (Option 2, binding):** an NPI is ineligible at 31 Dec *t* if it has any *observed* prior exclusion — reconstructed monthly exclusion event with `EXCLDATE` ≤ 31 Dec *t*, **or** current-LEIE `EXCLDATE` ≤ 31 Dec *t*, **or** official 2025–2026 reinstatement row with original `EXCLDATE` ≤ 31 Dec *t`. After any such observed exclusion the NPI is **permanently ineligible** (no re-entry after reinstatement).
2. **Left censoring:** absence of an observed prior exclusion is **not** proof of never-excluded. Pre-2018 event history is unobserved except for current-LEIE survivors and official 2025–2026 rein rows. This is left censoring, not class A.
3. **Eligible N:** Option 2 drops 18–36 PUF NPIs per year (not 6–15). PRIMARY positive counts are unchanged. Binding eligible N is in the freeze document, not the approximate eligible N quoted in the label-integrity audit.

Internet Archive monthly **reinstatement** files for 2018–2024 are listed on official-domain CDX (12/12 months) but were **not** ingested. They are **not** part of the primary source set. A predeclared sensitivity may ingest them later; it cannot become the primary rule after predictive results.

### Changelog of this freeze-time amendment edit

| Item | Before | After |
|---|---|---|
| Status line | ADOPTED FOR CONSTRUCTION | FORMALLY ADOPTED AND BINDING |
| Washout | current LEIE + official 2025–2026 rein when available | Option 2 observed-history permanent washout (freeze) |
| Eligible N | approximate audit figures | superseded by freeze Option-2 eligible N |
| Left censoring | disclosed as residual limitation | explicit binding rule: D ≠ A |
| Reinstatement | not fully specified | permanent ineligibility after any observed exclusion |
| Modeling | not started | still not started |

No predictive Experiment 2 result was used to make these edits.
