# Experiment 2 — Final Pre-Run Freeze

Amendment 01:
ADOPTED

Previous survivor labels:
SUPERSEDED

Historical event source:
Reconstructed monthly exclusion supplements — Grade B Internet Archive captures of official `oig.hhs.gov` monthly `*EXCL.csv` files for 2018-01 through 2024-12, plus Grade A live official 2025-01 through 2026-01 `*excl.csv` / `*rein.csv`. January 2025 `EXCLDATE`s are taken from Wayback `202412excl.csv` (official URL capture `20260204221514`). Current May 2026 LEIE `UPDATED.csv` is **not** an event census.

Washout rule:
OPTION 2 — observed-history permanent washout: ineligible at 31 Dec *t* if any reconstructed monthly exclusion, current-LEIE row, or official 2025–2026 reinstatement row has original `EXCLDATE` ≤ 31 Dec *t*; no re-entry after reinstatement.

Left-censoring rule:
Providers with no observed prior exclusion are class A-or-D, not proven never-excluded; pre-2018 event history is unobserved except current-LEIE survivors and official 2025–2026 rein rows.

Primary reason codes:
`1128a1`, `1128a3`, `1128b1`, `1128b7`, `1128aa` (normalized; raw LEIE form of the last code is `1128Aa`)

Final cohorts:
C2018 (train origin), C2019 (train / inner validation), C2021 (rolling OOT), C2022 (validation), C2023 (rolling OOT), C2024 (final locked test). C2020 is robustness-training only and is excluded from standalone reporting and from primary pooled OOT.

Final test:
C2024 (features 2024 → outcome 2025)

Final-test positives:
23

Pooled OOT positives:
107 (C2021+C2022+C2023+C2024 = 24+31+29+23)

Primary metric:
AUPRC

Gate C:
Unchanged from `docs/EXPERIMENT_2_SCOPE.md` §19 / Amendment 01 (still logically valid)

Outcome-versioning result status:
SECONDARY

READY_TO_TRAIN:
YES

**No predictive Experiment 2 model was trained. No Experiment 2 AUROC or AUPRC was computed.**

---

## 0. What this freeze is

This document formally adopts Amendment 01, recomputes the reconstructed monthly-event labels from the frozen files, freezes eligibility / washout / left censoring / reinstatement, and decides whether M0–M6 may be trained.

It does **not** amend Experiments 0 or 1.  
It does **not** overwrite `docs/EXPERIMENT_2_SCOPE.md` or `docs/EXPERIMENT_2_PROTOCOL.yaml`. Those files remain the historical pre-amendment protocol.  
It **does** supersede only the label-construction and historical-cohort provisions that Amendment 01 already revoked, plus the residual washout ambiguity Amendment 01 left open.

Machine-readable companions:

- `research/experiment_2/manifests/final_label_manifest.json`
- `research/experiment_2/manifests/final_feature_manifest.json`
- `research/experiment_2/manifests/final_protocol_manifest.json`

Verification script (no models): `research/experiment_2/scripts/pre_run_freeze_verify.py`

---

## 1. Phase 1 — Protocol history preserved; Amendment 01 adopted

| File | Role after this freeze |
|---|---|
| `docs/EXPERIMENT_2_SCOPE.md` | Historical pre-amendment protocol. **Not overwritten.** |
| `docs/EXPERIMENT_2_PROTOCOL.yaml` | Historical pre-amendment machine protocol. **Not overwritten.** |
| `docs/EXPERIMENT_2_PROTOCOL_AMENDMENT_01.md` | Binding construction correction. **Formally adopted.** |
| `docs/EXPERIMENT_2_PROTOCOL_AMENDMENT_01.yaml` | Binding construction YAML. **Formally adopted.** |
| `docs/EXPERIMENT_2_LABEL_INTEGRITY_AUDIT.md` | Authority for the amendment. Unchanged. |

Amendment 01 already recorded: reason; date 2026-08-16; discovery before any predictive Experiment 2 result; old method (current-LEIE `EXCLDATE` filter); new method (monthly exclusion-event reconstruction); old positives 31 / 19 / 14 / 21 / 31 / 27 / 22; new positives 34 / 23 / 14 / 24 / 31 / 29 / 23; Grade B archive-provenance limitation; unchanged F0/F1/F2, M0–M6, AUPRC, and Gate C numerical rules.

Freeze-time amendment edits (documented in the amendment changelog only):

- status line → FORMALLY ADOPTED AND BINDING
- washout pointer → Option 2 as specified here
- left censoring made explicit (D ≠ A)
- no positive counts changed
- no predictive result used

**Amendment 01: ADOPTED.**

**Old survivor-biased stack 31 / 19 / 14 / 21 / 31 / 27 / 22: SUPERSEDED.** Those integers may appear only as a label-audit contrast.

---

## 2. Phase 2 — Monthly-event labels recomputed

Events are assigned by `EXCLDATE` year, not by the supplement file’s calendar name. Duplicate identity/`EXCLDATE`/`EXCLTYPE` keys were collapsed (Grade A preferred over Grade B when both exist).

Identity key: usable 10-digit NPI if present, otherwise `NONPI|LASTNAME|FIRSTNAME|BUSNAME`, plus `EXCLDATE` plus normalized `EXCLTYPE`.

NPI validity: 10 digits, not blank, not `0`, not `0000000000`. Missing-NPI records cannot become positives.

PUF linkage: exact match of `Rndrng_NPI` to LEIE `NPI` against the frozen year-*t* NPI extracts.

### 2.1 All-event census (not the confirmatory counts)

| `EXCLDATE` year | Unique events | Unique NPI | PRIMARY unique NPI | Months | Grades |
|---:|---:|---:|---:|---:|---|
| 2018 | 2,358 | 469 | 243 | 12/12 | B |
| 2019 | 2,490 | 505 | 302 | 12/12 | B |
| 2020 | 2,251 | 529 | 293 | 12/12 | B |
| 2021 | 1,600 | 371 | 231 | 12/12 | B |
| 2022 | 2,534 | 629 | 328 | 12/12 | B |
| 2023 | 2,292 | 647 | 351 | 12/12 | B |
| 2024 | 3,195 | 887 | 435 | 12/12 | B + 1 A residual |
| 2025 | 2,583 | 718 | 357 | 12/12 | A + B (January) |

2023 unique-event census is **2,292**, two below the audit’s 2,294 `hist_event_rows`. The gap is duplicate-key collapse (9 raw within-year duplicate keys; net unique 2,292). PRIMARY unique NPI (351) and PUF-linked PRIMARY (29) are unchanged. This is not a confirmatory-label mismatch.

2024 contains **one** Grade A leftover event in official `2501excl.csv`: NPI `1558855973`, `1128b7`, `EXCLDATE=20241231`. That NPI is **not** in the 2023 or 2024 PUF and is **not** a C2023 or C2024 positive. C2023 confirmatory positives are Grade B only.

### 2.2 Binding PUF-linked PRIMARY counts (Option 2 washout)

These were recomputed from the frozen files. They were **not** forced to match Amendment 01. They matched.

| Cohort | Feature year | Outcome year | Months | Qualifying filter | PUF-linked PRIMARY before washout | Option 2 positives | Amendment 01 | Match |
|---|---:|---:|---:|---|---:|---:|---:|---|
| C2018 | 2018 | 2019 | 12/12 | PRIMARY + valid NPI | 34 | **34** | 34 | YES |
| C2019 | 2019 | 2020 | 12/12 | PRIMARY + valid NPI | 23 | **23** | 23 | YES |
| C2020 | 2020 | 2021 | 12/12 | PRIMARY + valid NPI | 14 | **14** | 14 | YES |
| C2021 | 2021 | 2022 | 12/12 | PRIMARY + valid NPI | 24 | **24** | 24 | YES |
| C2022 | 2022 | 2023 | 12/12 | PRIMARY + valid NPI | 31 | **31** | 31 | YES |
| C2023 | 2023 | 2024 | 12/12 | PRIMARY + valid NPI | 29 | **29** | 29 | YES |
| C2024 | 2024 | 2025 | 12/12 | PRIMARY + valid NPI | 23 | **23** | 23 | YES |

Current-LEIE-only washout and current-LEIE+official-rein washout produce the **same** 34 / 23 / 14 / 24 / 31 / 29 / 23 positives. Option 2 does not remove any reconstructed PRIMARY positive. Every one of those 178 NPI-years is class A-or-D (no observed prior exclusion).

### 2.3 Final label-table hashes

Sorted unique positive NPIs, one per line:

| Table | n | SHA-256 |
|---|---:|---|
| `research/experiment_2/derived/freeze/labels/C2018_primary_positives_option2.txt` | 34 | `8aefd6f1729f27bb1eea2aa8d915d10b7a5196ed78b7858cc15910d5a8ee992c` |
| `research/experiment_2/derived/freeze/labels/C2019_primary_positives_option2.txt` | 23 | `77a15a9b28fead4b351978b854d048267c63635d55bbe6ce37c6b4951590d1b2` |
| `research/experiment_2/derived/freeze/labels/C2020_primary_positives_option2.txt` | 14 | `bb57d1adeba0a5e8a8ff016dcda2f9b438c8ee5e34ebd6d4d99b549e1847c43a` |
| `research/experiment_2/derived/freeze/labels/C2021_primary_positives_option2.txt` | 24 | `b68f00ad64b958e75bcfedda5571f1ca9ec4449ba6901b903ccd6dcc380d823f` |
| `research/experiment_2/derived/freeze/labels/C2022_primary_positives_option2.txt` | 31 | `c2f013e60402e0624df34dd66c2da032785f54a180e7fded2dcd723b8c970a59` |
| `research/experiment_2/derived/freeze/labels/C2023_primary_positives_option2.txt` | 29 | `c0b2582006aa054b361d1a2d483515fc7135d12a31b81d1d9987059e1443996f` |
| `research/experiment_2/derived/freeze/labels/C2024_primary_positives_option2.txt` | 23 | `5af7fdfaba373c813468ee1fd4d975870b6abde247718fc32200589ddc3e4604` |

---

## 3. Phase 3 — Source provenance grades

Grades used here:

| Grade | Meaning | Allowed as Experiment 2 primary source? |
|---|---|---|
| **A** | Live official OIG source | Yes |
| **B** | Byte-retrievable Internet Archive capture of an original official OIG URL, verified as a LEIE-schema CSV | Yes (Amendment 01 pre-registered this) |
| **C** | Third-party archive with verifiable official provenance | No, not pre-registered |
| **D** | Unverifiable | No |

No Grade C or D file is used.

| Month block | Grade | Store |
|---|---|---|
| 2018-01 … 2024-12 monthly **exclusion** | **B** | `research/experiment_2/raw/oig_wayback_excl/` (84/84 files; SHA-256 match stored download meta) |
| 2025-01 … 2025-12 and 2026-01 monthly **exclusion** and **reinstatement** | **A** | `research/experiment_2/raw/oig_supplements/` (26/26 files; SHA-256 match stored official hashes) |
| Current LEIE `UPDATED.csv` (mtime 2026-05-19) | **A** | washout and comparison only; SHA-256 `9aee29ee97e21ae1f6f0b1c4349ef48bbd651ddb2409d3128b068c171f72acb6` |
| 2018–2024 monthly **reinstatement** (CDX lists 12/12 official-domain months) | **B available, not ingested** | not in the primary source set |

Cohort outcome-year grades:

| Cohort | Outcome year | Binding source grade |
|---|---|---|
| C2018–C2022 | 2019–2023 | **B** |
| C2023 | 2024 | **B** (one non-linked Grade A residual in the raw 2024 census) |
| C2024 | 2025 | **A + B** (pre-registered January hole fill) |

There is no silent mixing of unverifiable sources.

---

## 4. Phase 4 — Prior exclusion / washout

### 4.1 What can be known

For each NPI at cutoff 31 Dec *t*:

| Class | Meaning | Reconstructable from frozen sources? |
|---|---|---|
| **A** | Never previously excluded | **No.** Pre-2018 history is incomplete. |
| **B** | Previously excluded and still excluded at cutoff | **Partially yes.** Current-LEIE survivors with `EXCLDATE` ≤ *t* are B. Still-excluded-at-*t* people reinstated after *t* and before May 2026 are B at cutoff if their original exclusion is observed (2018+ monthly events, or official 2025–2026 rein). |
| **C** | Previously excluded and reinstated before cutoff | **Partially yes.** Proven C only when an official 2025–2026 `*rein.csv` row has original `EXCLDATE` ≤ *t* and `REINDATE` ≤ *t*. Monthly-event priors that are absent from current LEIE are **C_inferred**, not proven C. |
| **D** | Historical status unknown because event history predates recovered archives | **Yes, as a residual class.** Pre-2018 exclusions that ended before the current snapshot and are not in official 2025–2026 rein files are D. |

**D is not treated as A.**

Measured in the year-*t* PUF (observed-prior NPIs only):

| *t* | Observed-prior NPIs in PUF | B | C (official rein) | C_inferred |
|---:|---:|---:|---:|---:|
| 2018 | 26 | 13 | 0 | 13 |
| 2019 | 22 | 8 | 0 | 14 |
| 2020 | 22 | 9 | 0 | 13 |
| 2021 | 18 | 6 | 0 | 12 |
| 2022 | 29 | 9 | 0 | 20 |
| 2023 | 26 | 9 | 0 | 17 |
| 2024 | 36 | 15 | 1 | 20 |

All 178 reconstructed PRIMARY positives are class A-or-D.

### 4.2 Options evaluated (before any model)

| Option | Decision |
|---|---|
| **1** Strict historical washout (complete lifetime history) | **Rejected.** Cannot be implemented. Lifetime history does not exist. |
| **2** Observed-history washout | **ADOPTED.** Implementable on frozen sources. Maximizes defensibility without inventing unobserved history. |
| **3** First-observed-event design | Not a separate eligibility rule. Under Option 2 the outcome *is* the first observed qualifying event after an observed-history washout, with left censoring disclosed. |
| **4** Restrict cohorts to years with long lookback | **Rejected as primary.** A 5-year lookback (statutory minimum for `1128a1`/`1128a3`) would make *t* ≥ 2022 the first eligible feature year and drop the training pool below the frozen 50-positive floor. Predeclared as sensitivity only. |

Choice maximizes scientific defensibility of what can be *known*, not sample size. Option 4 as primary would make the study infeasible without making pre-2018 history known.

### 4.3 Binding eligibility rule (OPTION 2)

NPI *i* is **ineligible** for cohort *t* if **any** of the following hold:

1. a reconstructed monthly exclusion event has usable NPI *i* and `EXCLDATE` ≤ 31 Dec *t* (any `EXCLTYPE`);
2. the frozen current LEIE has NPI *i* and `EXCLDATE` ≤ 31 Dec *t* (any `EXCLTYPE`);
3. an official 2025–2026 reinstatement row has NPI *i* and original `EXCLDATE` ≤ 31 Dec *t`.

Otherwise *i* is eligible if and only if it appears on the year-*t* PUF.

After any observed historical exclusion the NPI is **permanently ineligible** in every later cohort.

### 4.4 Predeclared washout sensitivities (not primary; cannot replace Option 2 after results)

| ID | Rule |
|---|---|
| S-WASHOUT-CURRENT-ONLY | current LEIE only (the amendment-time rule) |
| S-LOOKBACK-K3 | Option 2, plus require feature year *t* ≥ 2020 (3 calendar years of recovered monthly history through *t*) |
| S-LOOKBACK-K5 | Option 2, plus require *t* ≥ 2022 (5 years; statutory mandatory-exclusion minimum) |
| S-IA-REIN | Option 2 plus Internet Archive 2018–2024 official-domain `*REIN.csv` if later ingested as Grade B |

S-IA-REIN may be run as a documented sensitivity. It must not become the primary rule after M0–M6 scores exist.

---

## 5. Phase 5 — Left censoring

Recoverable monthly exclusion history begins **2018-01**. That start date is a property of the recovered archive, not a chosen *K*.

For cohort *t*, observed lookback length = *t* − 2017 inclusive years (C2018 = 1 year; C2024 = 7 years).

No additional integer *K* is imposed on the primary design:

- The scientific target is **not already excluded at 31 Dec *t***, not lifetime-never-excluded.
- Still-excluded survivors are visible on the current LEIE regardless of 2018.
- A 5-year *K* matching the `1128a1`/`1128a3` statutory minimum would destroy the frozen training-pool floor.

**Left-censoring statement (binding):**

> Eligible providers with no observed prior exclusion are **not known to be never excluded**. Their pre-archive status is left-censored. Experiment 2 predicts a **new observed qualifying exclusion in year *t*+1 among PUF NPIs with no observed exclusion on or before 31 Dec *t***.

That is sufficient for a defensible washout. READY_TO_TRAIN is not blocked on this item.

---

## 6. Phase 6 — Reinstatement

Frozen rule for this first paper (simplest defensible design):

| Question | Binding answer |
|---|---|
| Does a reinstated provider become eligible again? | **No.** |
| After any observed historical exclusion? | **Permanently ineligible** in all later cohorts. |
| Repeat exclusions after reinstatement | Not a primary outcome. The first observed exclusion already removed the NPI. |
| Official 2025–2026 rein rows | Used only as additional *observed prior* evidence. |
| 2018–2024 Wayback rein files | Not in the primary source set. |

Re-entry after reinstatement cannot be implemented completely without the uningested 2018–2024 REIN archive. Permanent removal does not require those files.

---

## 7. Phase 7 — Reason-code freeze

Raw `EXCLTYPE` strings on the reconstructed monthly files (primary codes only):

| Raw string | n rows | Normalized |
|---|---:|---|
| `1128a1` | 7,664 | `1128a1` |
| `1128a3` | 2,463 | `1128a3` |
| `1128b1` | 239 | `1128b1` |
| `1128b7` | 200 | `1128b7` |
| `1128Aa` | 2 | `1128aa` |

Normalization remains: strip whitespace, case-fold. The only raw variant of the CMP code is `1128Aa`.

**PRIMARY_REASON_CODES** (binding): `1128a1`, `1128a3`, `1128b1`, `1128b7`, `1128aa`.

`1128Aa` / `1128aa` is retained for continuity with the master protocol. It contributes two reconstructed events, both NPI `1013087741` (`EXCLDATE` 2018-10-03 and 2020-04-30). That NPI is in the 2018 PUF only and is **not** a 2019–2025 confirmatory positive. It is **not** dropped to enlarge or shrink counts.

Sensitivity sets are unchanged: S-MAND, S-PLUS-LIC, S-PLUS-UNNEC, S-OBS, S-ANY, S-24M. They cannot replace PRIMARY after results. The primary set is **not** expanded.

---

## 8. Phase 8 — Final temporal cohorts

Eligible N = PUF unique NPI minus Option 2 washout.

| Cohort | N eligible | N pos | N neg | Prevalence | Source grade | Washout quality | Standalone-reportable |
|---|---:|---:|---:|---:|---|---|---|
| C2018 | 1,121,436 | 34 | 1,121,402 | 0.00303% | B | Option 2; 1-year observed lookback; left-censored | Count ≥20; **training origin only** |
| C2019 | 1,155,848 | 23 | 1,155,825 | 0.00199% | B | Option 2; 2-year lookback; left-censored | Count ≥20; **training / inner val only** |
| C2020 | 1,161,520 | 14 | 1,161,506 | 0.00121% | B | Option 2; 3-year lookback; COVID utilization | **NO** (<20) |
| C2021 | 1,198,736 | 24 | 1,198,712 | 0.00200% | B | Option 2; 4-year lookback; left-censored | **YES** (rolling OOT) |
| C2022 | 1,230,264 | 31 | 1,230,233 | 0.00252% | B | Option 2; 5-year lookback; left-censored | **YES** as **validation**, not confirmatory test |
| C2023 | 1,259,317 | 29 | 1,259,288 | 0.00230% | B | Option 2; 6-year lookback; left-censored | **YES** (rolling OOT) |
| C2024 | 1,296,703 | 23 | 1,296,680 | 0.00177% | A+B | Option 2; 7-year lookback; left-censored | **YES** (final test) |

C2020 is dropped from standalone reporting and from primary pooled OOT. It is **not** dropped from the file store.

Washout-list hashes:

| Cohort | n dropped | SHA-256 |
|---|---:|---|
| C2018 | 26 | `06c16737eb2e33b5ca9e55cb6c16a026a491a817752c3babe8bbfdbbbc6d6b5d` |
| C2019 | 22 | `53a0f502cbfc040c2c04ff183cf67abccb64243aa82e24e262e6f1298f59139c` |
| C2020 | 22 | `ef4b88a2c0a780ccf88460152cff3744a5f197fd8a8fec0fbe2d3f5fca7ed927` |
| C2021 | 18 | `618a9968d475627776f29e006fb98bcce8a5157a8a4127e075b9aeadd15bac8e` |
| C2022 | 29 | `aa5ff1795cf955a6afa35214fcae8aaadfcac47a29f73f0aba97b40861b4811b` |
| C2023 | 26 | `8a8ab705388fcb0cfdb5d8d8e2e53b66d8746c477dff3c5c8e725817c3130215` |
| C2024 | 36 | `f34e36043794b59c9ca87fdb65aa69599750e5f0f6daa2072d04ce36cbf4ca96` |

Power against frozen minima (not lowered):

| Requirement | Floor | Observed | OK? |
|---|---:|---:|---|
| Training-origin pool C2018+C2019 | 50 | 57 | YES |
| Final-test fit pool C2018+C2019+C2021+C2022+C2023 | 50 | 141 | YES |
| Standalone / final test | 20 | C2024 = 23 | YES |
| Pooled confirmatory OOT | 100 | 107 | YES |
| Calibration / ECE | 200 | 107 | **omit** |

---

## 9. Phase 9 — Train / validation / test freeze

Random provider split is **forbidden** as the primary external estimate. A random split of pooled NPI-years may appear only as an H4-style diagnostic and must be labeled as such.

### Exact rolling-origin schedule

| Stage | Fit (feature years) | Inner C selection | Year scored | Role | PRIMARY positives scored |
|---|---|---|---|---|---:|
| INITIAL TRAIN | 2018, 2019 | — | — | Training reservoir | 57 |
| ROLLING OOT R1 | 2018 | C selected on **C2019** AUPRC | **2021** | Rolling check | 24 |
| VALIDATION | 2018, 2019, 2021 | C selected on **C2022** AUPRC | **2022** | Validation (M2/M3/M4/M6 C lock) | 31 |
| ROLLING OOT R3 | 2018, 2019, 2021, 2022 | **C locked from validation** | **2023** | Rolling check | 29 |
| FINAL LOCKED TEST | 2018, 2019, 2021, 2022, 2023 | **C locked from validation** | **2024** | Headline temporal test | 23 |

**INITIAL TRAIN** = C2018 + C2019.  
**VALIDATION** = C2022.  
**ROLLING OOT EVALUATIONS** = C2021 and C2023.  
**FINAL LOCKED TEST** = C2024.

C2020 is **out** of every primary stage. Predeclared robustness only: one refit of the final-test models after adding 2020 to training. That refit does not choose C, does not touch C2024 labels, and does not score Gate C.

Pooled OOT companion = C2021+C2022+C2023+C2024 = **107**.  
C2022 M6/M2/M3/M4 scores used the same year to select C. Disclose that M6-family C2022 metrics are validation-tainted; M5 (RF) has no C search. Gate C headline is **C2024 M5**.

Imputation medians, scaler mean/std, and M6 C are fit only on that stage’s training years (C for R1 on C2019; C for later stages locked from C2022). The final test is not used to choose C, features, thresholds, or preprocessing.

The final test remains untouched until this freeze is accepted. This freeze **is** the lock of preprocessing rules, hyperparameters, feature mappings, and threshold-independent evaluation code.

---

## 10. Phase 10 — Underpowered 2020→2021 cohort

C2020 has **14** PRIMARY positives.

Frozen role:

- **not** a standalone primary performance estimate;
- **not** in primary pooled OOT;
- **not** in initial train, validation, or final test;
- **training-only robustness add-in** (the single predeclared final-test refit in §9);
- listed in the cohort table as UNDERPOWERED.

---

## 11. Phase 11 — Feature freeze

External families are unchanged. Correspondence to Experiment 1 is conceptual.

### EXTERNAL_F0 (7) — provider scale

`Tot_HCPCS_Cds`, `Tot_Benes`, `Tot_Srvcs`, `Tot_Sbmtd_Chrg`, `Tot_Mdcr_Alowd_Amt`, `Tot_Mdcr_Pymt_Amt`, `Tot_Mdcr_Stdzd_Amt`

All as published on the year-*t* by-Provider row. `Tot_Mdcr_Pymt_Amt` is the M1 ranker.

### EXTERNAL_F1 (11) — safe own-row rate/mix

| Feature | Formula |
|---|---|
| `pymt_per_bene` | `Tot_Mdcr_Pymt_Amt / Tot_Benes` |
| `svcs_per_bene` | `Tot_Srvcs / Tot_Benes` |
| `hcpcs_per_bene` | `Tot_HCPCS_Cds / Tot_Benes` |
| `alwd_to_sbmtd` | `Tot_Mdcr_Alowd_Amt / Tot_Sbmtd_Chrg` |
| `pymt_per_srvc` | `Tot_Mdcr_Pymt_Amt / Tot_Srvcs` |
| `drug_pymt_share` | `Drug_Mdcr_Pymt_Amt / Tot_Mdcr_Pymt_Amt` |
| `dual_share` | `Bene_Dual_Cnt / (Bene_Dual_Cnt + Bene_Ndual_Cnt)` |
| `Bene_Avg_Age` | as published |
| `Bene_Avg_Risk_Scre` | as published |
| `avg_cc_pct` | row-wise mean of non-missing `Bene_CC_*_Pct` columns listed below |
| `entity_individual` | 1 if `Rndrng_Prvdr_Ent_Cd == "I"`, else 0 |

Exact `avg_cc_pct` inputs (25 columns; 2017+ 81-field schema):

`Bene_CC_BH_ADHD_OthCD_V1_Pct`, `Bene_CC_BH_Alcohol_Drug_V1_Pct`, `Bene_CC_BH_Tobacco_V1_Pct`, `Bene_CC_BH_Alz_NonAlzdem_V2_Pct`, `Bene_CC_BH_Anxiety_V1_Pct`, `Bene_CC_BH_Bipolar_V1_Pct`, `Bene_CC_BH_Mood_V2_Pct`, `Bene_CC_BH_Depress_V1_Pct`, `Bene_CC_BH_PD_V1_Pct`, `Bene_CC_BH_PTSD_V1_Pct`, `Bene_CC_BH_Schizo_OthPsy_V1_Pct`, `Bene_CC_PH_Asthma_V2_Pct`, `Bene_CC_PH_Afib_V2_Pct`, `Bene_CC_PH_Cancer6_V2_Pct`, `Bene_CC_PH_CKD_V2_Pct`, `Bene_CC_PH_COPD_V2_Pct`, `Bene_CC_PH_Diabetes_V2_Pct`, `Bene_CC_PH_HF_NonIHD_V2_Pct`, `Bene_CC_PH_Hyperlipidemia_V2_Pct`, `Bene_CC_PH_Hypertension_V2_Pct`, `Bene_CC_PH_IschemicHeart_V2_Pct`, `Bene_CC_PH_Osteoporosis_V2_Pct`, `Bene_CC_PH_Parkinson_V2_Pct`, `Bene_CC_PH_Arthritis_V2_Pct`, `Bene_CC_PH_Stroke_TIA_V2_Pct`

### EXTERNAL_F2 (18)

F0 ∪ F1 in that order. F0 ∩ F1 = ∅.

### Handling rules

- Division by zero or missing denominator → NaN, then **training-year median** of that feature.
- Do **not** add one to a denominator.
- CMS small-cell suppression remains missing; `Drug_Sprsn_Ind` / `Med_Sprsn_Ind` are **not** features.
- No one-hot of `Rndrng_Prvdr_Type`.
- No full-table percentile/z-score, graph feature, LEIE field, or year ≠ *t* utilization.
- Confirmatory schema is the 81-field 2017+ header. Headers for 2017, 2018, 2020, 2022, 2023, and 2024 are byte-identical (81 fields). 2016 (56 fields, no `Bene_CC_*`) is **not** a confirmatory feature year.

Feature-dictionary SHA-256 (`dictionary_sha256` of the frozen object in `research/experiment_2/manifests/final_feature_manifest.json`):

`8294c7ed7e3c6cd39bfcdcae7ab9974599da0b6e27cdfc5369e535378e72c00c`

---

## 12. Phase 12 — Model freeze

No new model family. Ladder is exactly Amendment 01 / original Experiment 2 protocol.

| ID | Features | Fit | Frozen specification |
|---|---|---|---|
| **M0** | none | no | Constant score = training-stage prevalence. AUROC 0.5; AUPRC = π. |
| **M1** | `Tot_Mdcr_Pymt_Amt` | no | Raw value; higher = higher risk. |
| **M2** | F0 | yes | Same class as M6 on F0 only. |
| **M3** | F1 | yes | Same class as M6 on F1 only. |
| **M4** | F2 | yes | Same class as M6 on F2. |
| **M5** | F2 | yes | `RandomForestClassifier(n_estimators=200, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1)`. Other sklearn 1.9.0 defaults frozen: `criterion="gini"`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features="sqrt"`, `bootstrap=True`. |
| **M6** | F2 | yes | `LogisticRegression(penalty="l2", class_weight="balanced", max_iter=1000, solver="lbfgs", random_state=42, fit_intercept=True)`. **C** ∈ {0.01, 0.1, 1.0, 10.0} selected on the stage rule in §9. Features standardized with **training** mean/std only. |

`random_state=42` on LogisticRegression was not previously written down. It is frozen now on training-side reproducibility grounds only. No OOT score was inspected.

M2/M3/M4 each select their own C on the same validation rule.  
M5 has no C.  
No calibration model is fit (positives < 200).  
Forbidden: gradient boosting, deep learning, LLMs, extra families, test-driven C, threshold tuning on C2024.

Research environment: same class as Experiments 0/1 (CPython 3.12, sklearn 1.9.0). Do not retune to chase a sklearn-version number.

---

## 13. Phase 13 — Metric freeze

| Role | Metric |
|---|---|
| **Primary** | **AUPRC** (`sklearn.metrics.average_precision_score`) |
| Required companion | AUROC |
| Required normalized | Lift \(L = \mathrm{AUPRC} / \pi\) on the same scored set |
| Uncertainty | 1,000 percentile bootstrap of scored NPIs, seed 42, stratified on *Y* when both classes permit |
| Operating points | recall and precision at review rates {0.1%, 0.5%, 1%, 2%, 5%} of scored NPIs |
| Calibration | **omit** (pooled positives 107 < 200) |

Do not compare raw LEIE AUPRC to Kaggle AUPRC without lift.  
Thresholds are not moved because event counts changed from 22 to 23 on C2024.

---

## 14. Phase 14 — Gate C review

Existing Gate C (scope §19) remains **logically valid** after the label amendment.

| Clause | Why still valid |
|---|---|
| C2024 positives < 20 → INCONCLUSIVE | C2024 now has 23, still the correct floor |
| Pooled OOT < 50 → INCONCLUSIVE | Pooled OOT now 107 |
| AUROC CI spans both <0.65 and ≥0.80 → INCONCLUSIVE | Independent of label construction |
| Weak / partial / strong retention cutoffs | Different-label transfer bars; not functions of the old 22-count |
| Headline model M5 on C2024 | Unchanged |

**Gate C is not rewritten.**

Headline scoring remains C2024 M5 AUROC \(A_E\) and AUPRC lift \(L_E\), with pooled 2021–2024 as the required companion. If C2024 is INCONCLUSIVE but pooled OOT is decisive, report pooled as the Gate C basis and say so.

---

## 15. Phase 15 — Outcome-versioning result

The historical-label audit compared reconstructed monthly events with the May 2026 current LEIE. That comparison is a **pre-modeling measurement**, not predictive-model evidence.

Audit-published retention (audit key; already on the record):

| Event year | Historical events | Retention on current LEIE | Missing |
|---:|---:|---:|---:|
| 2019 | 2,490 | 84.0% | 16.0% |
| 2020 | 2,251 | 91.2% | 8.8% |
| 2021 | 1,600 | 94.3% | 5.7% |
| 2022 | 2,534 | 98.1% | 1.9% |
| 2023 | 2,294 | 97.6% | 2.4% |
| 2024 | 3,195 | 90.4% | 9.6% |
| 2025 | 2,583 | 95.7% | 4.3% |

Freeze recomputation with the **label identity key** (NPI-or-name, `EXCLDATE`, normalized `EXCLTYPE`):

| Event year | Unique events | Still on current LEIE | Missing | Extra on current |
|---:|---:|---:|---:|---:|
| 2019 | 2,490 | 88.19% | 11.81% | 5 |
| 2020 | 2,251 | 91.34% | 8.66% | 0 |
| 2021 | 1,600 | 94.31% | 5.69% | 8 |
| 2022 | 2,534 | 98.07% | 1.93% | 4 |
| 2023 | 2,292 | 97.73% | 2.27% | 5 |
| 2024 | 3,195 | 97.59% | 2.41% | 13 |
| 2025 | 2,583 | 98.45% | 1.55% | 2 |

Both comparisons support the same qualitative finding: a later current-LEIE snapshot is not an event history; older years and shorter authorities are more incomplete. Exact percentages depend on the match key. Cite the audit table as the pre-registered comparison and this freeze table as the identity-key recomputation. Do not shop between them after seeing models.

**Paper status: SECONDARY.**

It is a real measured result that belongs in the label-audit / methods section of the reliability paper. It is not the primary Experiment 2 external-validity result. It is more than a footnote limitation. It does not license a “benchmarks mislead” title.

---

## 16. Phase 16 — READY_TO_TRAIN gate

| # | Requirement | Status |
|---:|---|---|
| 1 | Amendment 01 formally binding | YES |
| 2 | Original protocol history preserved | YES |
| 3 | Survivor-biased labels excluded from modeling | YES |
| 4 | Reconstructed monthly-event labels reproduce deterministically | YES (34/23/14/24/31/29/23) |
| 5 | Source provenance grades acceptable | YES (A or B only) |
| 6 | Eligibility/washout rule frozen | YES (Option 2) |
| 7 | Left censoring explicitly handled | YES |
| 8 | Reason codes frozen | YES |
| 9 | Final cohorts frozen | YES |
| 10 | Train/validation/test timeline frozen | YES |
| 11 | Feature dictionary frozen | YES |
| 12 | Model definitions frozen | YES |
| 13 | Metrics frozen | YES |
| 14 | Gate C frozen | YES (unchanged) |
| 15 | Raw sources and label tables hashed | YES |
| 16 | No predictive Experiment 2 result yet observed | YES |

**READY_TO_TRAIN = YES**

---

## 17. What remains a limitation (not a block)

- LEIE NPI missingness ~89.7% of records; most exclusions never enter the Part B rendering PUF.
- Pre-2018 exclusion/reinstatement history is left-censored.
- 2018–2024 official-domain REIN files exist on the Internet Archive CDX and were not ingested.
- PUF files are R25/R26 reissues; publication lag vs 31 Dec *t* is disclosed.
- C2024 has only 23 positives; CIs will be wide.
- ECE is omitted.
- One 2024 `EXCLDATE` residual sits in official `2501excl.csv` and is not PUF-linked.
- 2024 Wayback vs current LEIE still has residuals in both directions at the audit’s key.

## 18. Integrity of this freeze

- `docs/EXPERIMENT_2_SCOPE.md` and `docs/EXPERIMENT_2_PROTOCOL.yaml` were not overwritten.
- Experiments 0 and 1 were not modified.
- No Experiment 2 RF, logistic, or other predictive model was trained.
- No Experiment 2 AUROC or AUPRC was computed.
- Survivor-biased labels are not the confirmatory outcome.

**Next action if this freeze is accepted:** run Experiment 2 M0–M6 exactly as frozen in this document.
