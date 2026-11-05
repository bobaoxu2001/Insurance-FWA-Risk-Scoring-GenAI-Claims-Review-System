# Experiment 1 — Frozen Scope

**Status:** FROZEN (not executed)
**Experiment 0 Gate A:** PASS
**Experiment 0 RF AUROC:** 0.9501
**Experiment 0 volume AUROC:** 0.9394
**Primary Experiment 1 question:** After reconstructing label provenance and removing provider-volume, target-adjacent, post-outcome, and otherwise decision-invalid features, how much independently meaningful predictive signal remains in the benchmark?
**Dataset provenance status:** STRONGLY SUPPORTED as a remapped CMS 2008–2010 DE-SynPUF / Medicare-claims-schema derivative; **not** checksum-verified as a named official SynPUF sample
**PotentialFraud provenance status:** UNKNOWN ORIGIN
**Label construction gate:** UNRESOLVED
**Primary metric:** AUROC (AUPRC required secondary)
**Feature sets:** F0 / F1 / F2 / F3
**Primary within-volume method:** Train-defined quintiles of `total_reimbursed` (Option A)
**Gate B1 rule:** PASS if F0 recovers F3 under the Experiment 0 H1 rule **and** F1 is ≥0.050 AUROC below F3; PARTIAL if only the volume-recovery side holds; FAIL if F1 itself recovers F3 and within-volume discrimination does not drop by ≥0.10 (when powered)
**Next step after scope:** Implement and run Experiment 1 only (`research/experiment_1/`), then score Gate B1. Do not start LEIE until that gate is scored.

This document does **not** amend `docs/RELIABILITY_AUDIT_RESEARCH_PROTOCOL.md`. It instantiates that protocol’s Kaggle feature families and RQ2 as Experiment 1.

No Experiment 1 model was trained. No Experiment 1 AUROC was computed.

---

## 1. Experiment 0 interpretation (binding)

Experiment 0 showed, on the official 80/20 seed-42 split:

| Quantity | Value |
|---|---:|
| RF (F3, leaky current set) AUROC | 0.9501 |
| Single-column `total_reimbursed` AUROC | 0.9394 |
| Δ | 0.0107 |
| Recovery | 98.87% |
| Paired Δ 95% CI | [−0.0049, 0.0273] |

**Allowed:** The current benchmark’s headline discrimination is substantially recoverable from a trivial reimbursement ranker under that split.

**Not allowed from Experiment 0 alone:** label construction; author intent; “all signal is volume”; real-world fraud predictability; LEIE conclusions; literature invalidity.

Experiment 1 tests whether that recovery still holds for a **semantic volume family**, whether **non-volume safe** features discriminate, whether **leaky** columns inflate F3, and whether ranking survives **inside volume strata**. It does not assume the answer.

---

## 2. Dataset provenance

### 2.1 Local object (Experiment 0)

| Field | Value |
|---|---|
| Local modeling file | `data/processed/provider_modeling_table.csv` |
| SHA-256 | `302c9bad44399391fee3058cb307ff6a8d766b0440ea1f8bf68b96d84ea887dd` |
| Rows | 5,410 providers |
| How created | `src/provider_feature_engineering.py` + `src/graph_features.py` from Kaggle Train CSVs |

### 2.2 Immediate upstream (local raw)

| Local file | SHA-256 | Role |
|---|---|---|
| `data/raw/Train-1542865627584.csv` | `09315a0e0c262ddfb91df15df76b196a80de2ff1001fad46b362b562df2e7e43` | Provider + `PotentialFraud` Yes/No only |
| `data/raw/Train_Beneficiarydata-1542865627584.csv` | `1fb7fb14efeaae04b970bfeb3176cdf938c755748217377109081d6dae01ecfd` | Beneficiary KYC / chronic flags |
| `data/raw/Train_Inpatientdata-1542865627584.csv` | `395bc2d01a102bf44a26ba4b36c63e7086943eaf2d5d1489c776bf47d1613ac0` | Inpatient claims |
| `data/raw/Train_Outpatientdata-1542865627584.csv` | `f532ed7e25f50d6abf3ba89ceeb2a23e2a352792f90d086b13999a561fd23889` | Outpatient claims |

These filenames and the two-column label file match the Kaggle dataset **Healthcare Provider Fraud Detection Analysis** (`rohitrox/healthcare-provider-fraud-detection-analysis`, CC0). Project `data/README.md` records that URL. Transformations from those four Train files to the modeling table are in-repo and reproducible.

### 2.3 Kaggle artifact

- **Organization:** Kaggle user Rohit Anand Gupta (`rohitrox`)
- **License:** CC0 Public Domain
- **Uploader description (primary Kaggle card):** inpatient, outpatient, and beneficiary tables; goal is to “predict the potentially fraudulent providers.” The card does **not** state a CMS file name, SynPUF sample ID, or label rule.
- **Kaggle discussion (secondary):** users asked “How did you create the labels for the data??” — evidence that the mechanism was not published on the card.

### 2.4 Further upstream (claims values)

| Claim | Status | Evidence |
|---|---|---|
| Official CMS DE-SynPUF is **synthetic** Medicare claims for software testing | **VERIFIED** | CMS DE-SynPUF landing page and Data Users Guide: generated to protect PHI; purposes include software development, not outcome research |
| Official DE-SynPUF has **no** `PotentialFraud` column | **VERIFIED** | CMS DE-SynPUF codebook / file inventory: Beneficiary Summary, Inpatient, Outpatient, Carrier, PDE; linking key `DESYNPUF_ID`; no fraud/exclusion label file |
| Local beneficiary/claims **schema** matches CMS 2008–2010 SynPUF / MBSF layout | **STRONGLY SUPPORTED** | 11 `ChronicCond_*` including CMS misspelling `Osteoporasis`; `NoOfMonths_PartACov/PartBCov`; `IPAnnualReimbursementAmt` / `OPAnnual*`; Race codes {1,2,3,5}; chronic coding 1=Yes, 2=No; claim window 2008–2009 |
| Local files **are** a named official SynPUF sample (DE1.0 Sample *k*) | **UNKNOWN** | No checksum against CMS sample files; IDs were remapped |
| Identifiers remapped | **STRONGLY SUPPORTED** | Official: `DESYNPUF_ID`, facility `PRVDR_NUM`, physician NPIs. Local: `BeneID` (`BENE…`), `Provider` (`PRVxxxxx`), `PHY######` |
| Values are **real identified Medicare claims** | **REFUTED as a claim we may make** | Public CC0 Kaggle dump of identified claims would violate CMS/PHI practice; schema is SynPUF-like; CMS SynPUF is synthetic by definition. We still lack a file-level checksum. |

### 2.5 Provenance graph (evidence-qualified)

```
CMS 2008–2010 DE-SynPUF
  [VERIFIED: official synthetic claims product; no fraud label]
        │
        │  undocumented remap of IDs + addition of PotentialFraud
        │  [STRONGLY SUPPORTED schema; UNKNOWN exact transform]
        ▼
Kaggle rohitrox “Healthcare Provider Fraud Detection Analysis” (CC0)
  Train_* claims/beneficiary + Train-*.csv labels
        │
        │  download (manual); SHA-256 recorded in Experiment 0
        ▼
Local data/raw/Train_*.csv
        │
        │  provider_feature_engineering.py + graph_features.py
        │  [VERIFIED in repo]
        ▼
data/processed/provider_modeling_table.csv  ← Experiment 0/1 table
```

**Allowed provenance sentence:** The Experiment 0 table is a project-built provider aggregation of the Kaggle educational benchmark, whose claim/beneficiary schema is consistent with CMS DE-SynPUF synthetic Medicare files and whose provider/physician/beneficiary IDs have been remapped.

**Forbidden provenance sentence:** “We analyze official CMS DE-SynPUF sample X” or “these are real Medicare claims.”

---

## 3. Target provenance (`PotentialFraud`)

### 3.1 What is observed locally

- Exists **only** in `Train-1542865627584.csv` as `Provider,PotentialFraud` with values `Yes`/`No`.
- `src/data_ingestion.py` `load_provider_labels` maps yes→1, no→0 and inner-joins onto the provider table.
- Not present on claim rows. Not present in official DE-SynPUF file layouts.

### 3.2 Evidence table

| Hypothesis | Status | Why |
|---|---|---|
| Label existed in official CMS DE-SynPUF | **REFUTED** | CMS SynPUF has no such field |
| Label is an adjudicated SIU / DOJ / OIG outcome on these IDs | **UNKNOWN** (no supporting document); **not allowed as a claim** | Remapped `PRVxxxxx` IDs cannot be joined to LEIE; no codebook |
| Label was human-annotated by clinicians | **UNKNOWN** | No annotation protocol |
| Label was algorithmically constructed (including from volume) | **PLAUSIBLE** | Extreme reimbursement gradient (Q1 flag rate 0.18% vs Q5 39.8%); Experiment 0 recovery 98.87%; Kaggle users asked how labels were created and no public rule appeared. **Not VERIFIED.** |
| Label was thresholded from `total_reimbursed` or a published rule | **UNKNOWN** | No script, no threshold, no deterministic reconstruction attempted as a *claim* in this scope phase |
| Uploader added the column on Kaggle | **STRONGLY SUPPORTED** | Separate 2-column file; absent from CMS layouts; card does not cite an external label source |

### 3.3 Chosen status

**UNKNOWN ORIGIN**

Not REAL EVENT LABEL. Not HUMAN-ANNOTATED (undocumented). Not SYNTHETIC LABEL as a verified generator output (unlike `src/synthetic_data_generation.py`). Not CONSTRUCTED HEURISTIC LABEL (plausible, unproven). Not PROXY LABEL (no named proxy such as LEIE).

### 3.4 Allowed paper claims about the target

- We may call it the **benchmark-supplied provider flag** (`PotentialFraud`).
- We may say official CMS SynPUF does not contain this label.
- We may say the construction rule is **unpublished**.
- We may **not** say “labels are volume-derived” unless LABEL_CONSTRUCTION_GATE later upgrades (it is UNRESOLVED).
- We may **not** claim fraud-detection performance.

---

## 4. Label semantics

Same permission matrix as the master protocol:

| Use of `PotentialFraud` | Allowed? |
|---|---|
| Fraud detection | **No** |
| FWA detection | **No** |
| Benchmark-flag prediction | **Yes** |
| Exclusion prediction | **No** |
| Quality/enforcement prediction | **No** |

Experiment 1 studies **benchmark-flag discrimination**, not fraud.

---

## 5. Full feature dictionary

All 32 columns used by the Experiment 0 Random Forest. Classes are **semantic**. Correlation with the flag was **not** used to assign class.

| Feature | Raw / derived | Meaning | Decision-time? | Volume? | Target-adjacent? | Leakage | Final class |
|---|---|---|---|---|---|---|---|
| `inpatient_claim_count` | Derived (count of IP rows) | Number of inpatient claims | Yes, from history | Yes (count) | No evidence | None beyond usual aggregation | **VOLUME** |
| `outpatient_claim_count` | Derived | Number of outpatient claims | Yes | Yes | No evidence | None | **VOLUME** |
| `total_claims` | Derived | IP+OP claim count | Yes | Yes | No evidence | None | **VOLUME** |
| `inpatient_ratio` | Derived | IP claims / total claims | Yes | No (share) | No evidence | None | **NON_VOLUME_SAFE** |
| `unique_beneficiaries` | Derived | IP unique + OP unique (not a set union; construction defect) | Yes | Yes (panel size) | No evidence | None | **VOLUME** |
| `claim_frequency_per_beneficiary` | Derived | total_claims / unique_beneficiaries | Yes | No (rate) | No evidence | None | **NON_VOLUME_SAFE** |
| `unique_attending_physicians` | Derived | Distinct attending IDs (max of IP/OP nunique) | Yes | Yes (staff/scale) | No evidence | None | **VOLUME** |
| `unique_operating_physicians` | Derived | Distinct operating IDs | Yes | Yes | No evidence | None | **VOLUME** |
| `unique_other_physicians` | Derived | Distinct other IDs | Yes | Yes | No evidence | None | **VOLUME** |
| `total_inpatient_reimbursed` | Derived | Sum `InscClaimAmtReimbursed` IP | Yes | Yes ($) | No evidence | None | **VOLUME** |
| `avg_ip_reimbursed_per_claim` | Derived | Mean IP reimbursement | Yes | No (intensity) | No evidence | None | **NON_VOLUME_SAFE** |
| `total_outpatient_reimbursed` | Derived | Sum OP reimbursement | Yes | Yes ($) | No evidence | None | **VOLUME** |
| `avg_op_reimbursed_per_claim` | Derived | Mean OP reimbursement | Yes | No | No evidence | None | **NON_VOLUME_SAFE** |
| `total_ip_deductible` | Derived | Sum IP deductible | Yes | Yes ($) | No evidence | None | **VOLUME** |
| `total_op_deductible` | Derived | Sum OP deductible | Yes | Yes ($) | No evidence | None | **VOLUME** |
| `total_reimbursed` | Derived | IP$ + OP$ | Yes | Yes ($) | No evidence | None | **VOLUME** |
| `total_deductible_amount` | Derived | IP+OP deductible | Yes | Yes ($) | No evidence | None | **VOLUME** |
| `inpatient_reimbursement_share` | Derived | IP$ / total$ | Yes | No (share) | No evidence | None | **NON_VOLUME_SAFE** |
| `avg_chronic_conditions` | Derived | Mean chronic-condition count on the panel | Yes | No (mix) | No evidence | None | **NON_VOLUME_SAFE** |
| `avg_admission_duration` | Derived | Mean IP length of stay | Yes | No (clinical intensity) | No evidence | None | **NON_VOLUME_SAFE** |
| `max_admission_duration` | Derived | Max IP length of stay | Yes | No (not a sum) | No evidence | None | **NON_VOLUME_SAFE** |
| `diagnosis_code_diversity` | Derived | Mean unique diagnosis codes per claim | Yes | No (coding mix) | No evidence | None | **NON_VOLUME_SAFE** |
| `procedure_code_diversity` | Derived | Mean unique procedure codes per claim | Yes | No | No evidence | None | **NON_VOLUME_SAFE** |
| `provider_volume_percentile` | Derived | `total_claims.rank(pct=True)` on **full** table | No (uses future/test ranks) | Underlying is volume | No evidence | **Yes** — full-cohort rank | **LEAKY** |
| `avg_reimbursed_per_claim` | Derived | total_reimbursed / total_claims | Yes | No (intensity) | No evidence | None | **NON_VOLUME_SAFE** |
| `reimbursement_outlier_score` | Derived | z-score of avg reimbursement using **full-table** median/std | No (uses test-set moments) | No (intensity scale) | No evidence | **Yes** — full-cohort moments | **LEAKY** |
| `reimbursement_per_beneficiary` | Derived | total$ / unique_beneficiaries | Yes | No (intensity) | No evidence | None | **NON_VOLUME_SAFE** |
| `beneficiary_sharing_rate` | Derived | Fraction of panel shared with other providers; **full-graph** | Not as currently built | No (rate) | No evidence | **Yes** — transductive graph | **LEAKY** |
| `avg_co_provider_count` | Derived | Mean other providers per beneficiary; **full-graph** | Not as currently built | Count-like but graph | No evidence | **Yes** — transductive | **LEAKY** |
| `physician_sharing_rate` | Derived | Fraction of attendings who also bill elsewhere; **full-graph** | Not as currently built | No (rate) | No evidence | **Yes** — transductive | **LEAKY** |
| `provider_clustering_coefficient` | Derived | Clustering on projected provider graph; **full-graph** | Not as currently built | No | No evidence | **Yes** — transductive | **LEAKY** |
| `provider_pagerank` | Derived | PageRank on projected graph; **full-graph** | Not as currently built | Correlated with degree/size | No evidence | **Yes** — transductive | **LEAKY** |

**Not in the RF (IDENTIFIER / ADMINISTRATIVE):** `Provider`, `median_claim_date`, `PotentialFraud`.

**LABEL_ADJACENT:** none. No feature has provenance evidence of being an input to the unpublished label rule. Strength of association is **not** leakage.

**QUESTIONABLE:** none remaining after the 32-way classification.

**Construction notes (not class changes):** `unique_beneficiaries` double-counts beneficiaries in both IP and OP; physician unique counts use `max(IP, OP)` not a union. These are measurement defects inside VOLUME.

---

## 6. Frozen feature-family taxonomy

Immutable for Experiment 1. Matches master protocol §8.1.

### VOLUME_FEATURES (`F_VOLUME` = F_SIZE ∪ F_REVENUE)

```
inpatient_claim_count
outpatient_claim_count
total_claims
unique_beneficiaries
unique_attending_physicians
unique_operating_physicians
unique_other_physicians
total_inpatient_reimbursed
total_outpatient_reimbursed
total_reimbursed
total_ip_deductible
total_op_deductible
total_deductible_amount
```

Semantic rule: **provider-scale magnitude** (counts of claims, people, or dollars). Not included merely because of Experiment 0 correlation.

### NON_VOLUME_SAFE

```
inpatient_ratio
claim_frequency_per_beneficiary
avg_ip_reimbursed_per_claim
avg_op_reimbursed_per_claim
avg_reimbursed_per_claim
reimbursement_per_beneficiary
inpatient_reimbursement_share
avg_chronic_conditions
avg_admission_duration
max_admission_duration
diagnosis_code_diversity
procedure_code_diversity
```

Semantic rule: rates, shares, means, maxima, or coding mix available from a provider’s own history without full-cohort or full-graph statistics.

### LEAKY_FEATURES

```
provider_volume_percentile          # full-table rank of total_claims
reimbursement_outlier_score         # full-table z of avg reimbursement
beneficiary_sharing_rate            # full-graph
avg_co_provider_count               # full-graph
physician_sharing_rate              # full-graph
provider_clustering_coefficient     # full-graph
provider_pagerank                   # full-graph
```

Reasons are **computational chronology**, not predictive strength.

### LABEL_ADJACENT_FEATURES

```
(empty)
```

### QUESTIONABLE_FEATURES

```
(empty)
```

**Coverage:** 13 + 12 + 7 + 0 + 0 = 32. No RF column uncategorized.

---

## 7. Exact F0–F3 lists

These lists are frozen. They will be hashed before Experiment 1 execution. Do not edit after seeing results.

### F0 — VOLUME ONLY (13)

Exactly `VOLUME_FEATURES` above. This is **not** Experiment 0’s single column. Experiment 0 remains the one-variable historical reference.

### F1 — NON-VOLUME SAFE (12)

Exactly `NON_VOLUME_SAFE` above. No volume, leaky, label-adjacent, or questionable columns.

### F2 — LEAK-FREE ALL (25)

`F0 ∪ F1` (VOLUME + NON_VOLUME_SAFE). Excludes all 7 LEAKY columns.

### F3 — CURRENT FULL BENCHMARK (32)

The Experiment 0 RF feature list, in that order:

```
inpatient_claim_count, outpatient_claim_count, total_claims, inpatient_ratio,
unique_beneficiaries, claim_frequency_per_beneficiary,
unique_attending_physicians, unique_operating_physicians, unique_other_physicians,
total_inpatient_reimbursed, avg_ip_reimbursed_per_claim,
total_outpatient_reimbursed, avg_op_reimbursed_per_claim,
total_ip_deductible, total_op_deductible, total_reimbursed, total_deductible_amount,
inpatient_reimbursement_share, avg_chronic_conditions,
avg_admission_duration, max_admission_duration,
diagnosis_code_diversity, procedure_code_diversity,
provider_volume_percentile, avg_reimbursed_per_claim, reimbursement_outlier_score,
reimbursement_per_beneficiary, beneficiary_sharing_rate, avg_co_provider_count,
physician_sharing_rate, provider_clustering_coefficient, provider_pagerank
```

F3 is the reference for “current benchmark,” including known leaks.

**Remaining leak in F0–F2 preprocessing:** Experiment 1A keeps Experiment 0’s full-table median imputation so family contrasts are not confounded by a new imputer. That leak is small (few missing columns; `total_reimbursed` had zero missing). It is disclosed; it is **not** a license to put leaky *features* into F0–F2.

---

## 8. Experiment 1A — Feature-family decomposition

**Question:** How much benchmark AUROC survives outside volume and leaky columns?

| Control | Value |
|---|---|
| Dataset | `data/processed/provider_modeling_table.csv` (same hash as Exp 0) |
| Target | `PotentialFraud` |
| Split | Exact Exp 0 split (assert test Provider SHA-256 `fd4c069686ea05cdf6ec70bdd49c4c42966aa4c12721dfa735f6aa4728abcc30`) |
| Seed | 42 |
| Model | `RandomForestClassifier(n_estimators=200, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1)` |
| Imputation | Full-table median **before** split, as in `src/modeling.py` |
| Tuning | **None.** Same hyperparameters for F0, F1, F2, F3 |

Compare four RFs only. Do not add LR/GB in 1A. Do not select extra columns.

Also report, as a **reference row only**, the Experiment 0 single-column `total_reimbursed` AUROC 0.9394. Do not retune or replace F0 with that ranker.

---

## 9. Experiment 1B — Within-volume evaluation (primary = Option A)

**Why:** High AUROC can come from ranking large providers above small ones.

**Primary method (frozen):** Option A — strata on **train-defined** quintiles of `total_reimbursed`.

1. Compute quintile edges on **train** `total_reimbursed` only (`pd.qcut`, 5 bins, `duplicates="drop"`).
2. Assign test rows with those edges (`pd.cut`).
3. Inside each test stratum, compute F3 (and F0, F1, F2) AUROC **only if** test positives ≥ 15 **and** test n ≥ 50. Otherwise mark `UNDERPOWERED`.
4. **Primary H1D contrast:** F3 AUROC on the **pooled test set excluding the top train-quintile** (Q1–Q4 pooled), if that pool has ≥ 15 positives; else H1D = `INCONCLUSIVE`.

**Robustness (not primary, run only after 1B primary is locked):**

- Option B: inverse-volume weights on test (weight ∝ 1 / train-quintile size) — report, do not decide H1D.
- Option C: residualization — **appendix only**, not a decision metric.

Do not change the stratum variable after seeing results. The stratum variable is `total_reimbursed` because Experiment 0 predeclared it as the volume ranker, not because a search over strata will be allowed.

---

## 10. Experiment 1C — Incremental signal beyond volume

**Question:** Does adding NON_VOLUME_SAFE features improve discrimination beyond the volume family?

**Frozen comparisons (same split, same RF spec):**

1. F0 (volume family RF)
2. F2 (volume + non-volume safe)
3. F3 (current full, includes leaks) — contamination reference, not “valid increment”

**Primary incremental quantity:**

\[
\Delta_{2-0} = \mathrm{AUROC}(F2) - \mathrm{AUROC}(F0)
\]

Secondary: same Δ on AUPRC; same Δ inside the top train-quintile (if powered).

**Predeclared reading:** incremental **benchmark** signal exists if \(\Delta_{2-0} \ge 0.020\) **and** the paired-bootstrap 95% CI for \(\Delta_{2-0}\) excludes 0.

This is **not** a causal claim and **not** a fraud-signal claim.

Do **not** interpret F3 − F0 as valid increment (that mix includes leaky columns).

---

## 11. Metrics

Prevalence on this table is 9.35% (test 9.33%). That is **moderate**, not LEIE-extreme. The master protocol already set Kaggle **primary = AUROC** so Experiment 1 can be compared to Experiment 0.

| Role | Metric |
|---|---|
| **Primary** | Test AUROC |
| **Required secondary** | Test AUPRC |
| Optional | Precision/recall at 5% review rate |
| Not required in Exp 1 | Brier, ECE, calibration slope |

AUPRC must be reported for F0–F3 but **must not** be used to overturn Experiment 0’s AUROC conclusion.

---

## 12. Statistical plan

- Same test units as Experiment 0 (providers).
- 1,000 paired stratified bootstraps, seed 42, as in Experiment 0.
- Report 95% CIs for each family’s AUROC and for Δ(F3−F0), Δ(F3−F1), Δ(F3−F2), Δ(F2−F0).
- H1A–H1C are decided on **point estimates** with frozen thresholds (same style as Experiment 0 H1). Bootstrap does not redefine them.
- H1D uses the powered-stratum rule in §9; if underpowered, status is INCONCLUSIVE, not FAIL.
- No test-driven feature selection.
- Abort Experiment 1 if F3 AUROC differs from Experiment 0 RF 0.9501 by **more than 0.010** (reproduction of F3).

---

## 13. Numeric hypotheses

Aligned with master-protocol magnitudes. **Not** to be moved after seeing Experiment 1 output.

### H1A — Volume-family recovery

Let \(A_0=\mathrm{AUROC}(F0)\), \(A_3=\mathrm{AUROC}(F3)\).

**Supported if** \(A_0/A_3 \ge 0.95\) **or** \(A_3-A_0 \le 0.030\).

### H1B — Non-volume weakness

Let \(A_1=\mathrm{AUROC}(F1)\).

**Supported if** \(A_3-A_1 \ge 0.050\).

“Materially worse” = 0.050 AUROC below F3.

### H1C — Leak-free degradation

Let \(A_2=\mathrm{AUROC}(F2)\).

**Supported if** \(A_3-A_2 \ge 0.020\).

Matches master-protocol H2 (leaky vs leak-free).

### H1D — Within-volume degradation

If Q1–Q4 pooled test positives ≥ 15:

**Supported if** \(\mathrm{AUROC}(F3 \mid Q1\text{–}Q4) \le A_3 - 0.10\).

Else **INCONCLUSIVE**.

### H1E — Incremental safe signal (1C)

**Supported if** \(A_2-A_0 \ge 0.020\) and paired CI excludes 0.

H1E can be true together with H1A (volume still dominates; a small increment exists).

---

## 14. Falsification rules

| ID | Rule (point estimates) | Effect on narrative |
|---|---|---|
| **FA** | \(A_1/A_3 \ge 0.95\) or \(A_3-A_1 \le 0.030\) | Non-volume safe features recover the benchmark. Volume-only headline must be narrowed. |
| **FB** | H1D powered **and** \(A_3(Q1\text{–}Q4) > A_3 - 0.05\) | Within-volume discrimination stays high. “Just ranking large vs small” is weakened. |
| **FC** | \(A_3-A_2 < 0.010\) | Current leaky extras add almost nothing. Leakage is real but not the performance story. |
| **FD** | Later provenance shows independent real misconduct labels | LABEL_CONSTRUCTION_GATE → REFUTED; paper becomes a volume-confounded **real-label** study, not a heuristic-audit study |

FA or FB (powered) prevents Gate B1 PASS. FD is a documentation event, not an AUROC event.

---

## 15. Label Construction Gate

# LABEL_CONSTRUCTION_GATE: **UNRESOLVED**

| Outcome | Meaning | Current |
|---|---|---|
| CONFIRMED | Direct rule/script/uploader admission | No |
| STRONGLY SUPPORTED | Compelling indirect evidence **and** no contrary document | Not met as a *wording license* for “labels are volume-derived” |
| **UNRESOLVED** | Insufficient evidence | **Yes** |
| REFUTED | Evidence of independent labeling | No |

**Manuscript must not say** “labels are volume-derived” or “the target was generated from reimbursement” while this gate is UNRESOLVED.

Allowed: “volume strongly predicts the unpublished benchmark flag (Experiment 0/1); the flag’s construction rule is not documented.”

---

## 16. Gate B1 — Benchmark artifact / volume confounding

Scored **after** Experiment 1A–1B point estimates exist.

### PASS

H1A supported **and** H1B supported.

Interpretation: benchmark discrimination substantially depends on provider volume; safe non-volume features do not recover F3.

### PARTIAL

H1A supported **and** H1B **not** supported.

Interpretation: volume clearly matters, but substantial non-volume valid signal remains.

### FAIL

FA holds (F1 recovers F3) **and** (H1D is INCONCLUSIVE **or** FB holds).

Interpretation: safe non-volume information independently explains most performance and/or within-volume discrimination remains strong.

If H1A fails but H1B holds (volume family weak, non-volume also weak): **PARTIAL** with a written note that something else (leaks or a thin residual) is doing the work; inspect H1C before any paper sentence.

Gate B1 does **not** require LABEL_CONSTRUCTION_GATE to leave UNRESOLVED.

---

## 17. Allowed claims (after Experiment 1, if gates match)

| If | May say |
|---|---|
| H1A | “A semantic provider-volume family recovers most official-split AUROC of the current RF.” |
| H1B | “Non-volume safe features alone do not recover the current RF.” |
| H1C | “Removing full-table/full-graph features changes AUROC by at least 0.020.” |
| H1D supported | “Discrimination weakens among providers outside the top reimbursement quintile.” |
| H1E | “Adding safe non-volume features incrementally improves AUROC beyond the volume family.” |
| Gate B1 PASS | “Benchmark performance substantially depends on provider volume under the standard split.” |
| Provenance as now | “Claim/beneficiary schema is consistent with CMS DE-SynPUF; `PotentialFraud` is an unpublished added flag.” |

---

## 18. Forbidden claims

- “Fraud detection is impossible.”
- “The benchmark is fully valid.”
- “Labels were fabricated / leaked by the authors.”
- “Labels are volume-derived.” (blocked by UNRESOLVED gate)
- “These are real Medicare fraud outcomes.”
- “This is official DE-SynPUF sample *k*.” (no checksum)
- “Non-volume features are useless” if only F1 < F3 but H1E holds.
- “F3 − F0 is valid incremental clinical signal.”
- Any LEIE, calibration, review-budget, or LLM claim from Experiment 1.

---

## 19. Implementation plan (do not implement in this phase)

Isolated tree; do not edit `research/experiment_0/run_experiment_0.py` except later optional import of hash/split helpers.

```
research/experiment_1/
  README.md
  run_experiment_1.py
  feature_sets.py          # frozen F0–F3 lists; hashed at start
  configs/experiment_1.yaml
  results/
  manifests/
  tests/test_feature_sets.py   # 32-coverage, disjoint leak vs F1, F2=F0∪F1
```

Runner must:

1. Verify modeling-table SHA-256 matches Experiment 0.
2. Reconstruct the Exp 0 split; assert test Provider hash.
3. Fit four RFs (F0–F3) with frozen hyperparameters.
4. Abort if \|AUROC(F3) − 0.9501\| > 0.010.
5. Write 1A metrics, 1B strata, 1C deltas, bootstrap, Gate B1, H1A–H1E, LABEL_CONSTRUCTION_GATE still UNRESOLVED unless new docs appear.
6. Not search extra features.

---

## 20. LEIE dependency decision

**NEXT AFTER EXPERIMENT 1** (do not start now).

Reason: Experiment 1 can only speak about the **benchmark flag**. Even if Gate B1 PASS, an external year-forward exclusion proxy is still required for master-protocol RQ3 / Gate B. If Gate B1 FAIL, LEIE is still required, because a strong F1 would make an external label *more* interesting, not less.

LEIE is **not** necessary to score Gate B1. It is the **next** confirmatory study after Experiment 1 is written up.

---

## 21. Provenance search log

Access date for all rows: **2026-08-16**.

| Source | Organization | Date | URL | Primary? | Supports |
|---|---|---|---|---|---|
| CMS 2008–2010 DE-SynPUF landing page | CMS | page current as of access | https://www.cms.gov/data-research/statistics-trends-and-reports/medicare-claims-synthetic-public-use-files/cms-2008-2010-data-entrepreneurs-synthetic-public-use-file-de-synpuf | **Primary** | SynPUF is synthetic; purpose is software/testing |
| CMS SynPUF index | CMS | as of access | https://www.cms.gov/data-research/statistics-trends-and-reports/medicare-claims-synthetic-public-use-files | **Primary** | Official SynPUF family; DUG/codebook links |
| DE 1.0 Codebook (CMS) | CMS | 2013 codebook vintage | https://www.cms.gov/files/document/de-10-codebook.pdf-0 | **Primary** | `DESYNPUF_ID`; no PotentialFraud file |
| Kaggle dataset card | Kaggle / rohitrox | undated card | https://www.kaggle.com/datasets/rohitrox/healthcare-provider-fraud-detection-analysis | **Primary for the benchmark artifact** | File names; CC0; no label rule |
| Kaggle discussion index | Kaggle users | undated | https://www.kaggle.com/rohitrox/healthcare-provider-fraud-detection-analysis/discussion | Secondary | Users asked how labels were created |
| Local `Train-*.csv` + `data_ingestion.py` | This repo | as committed | local | **Primary** | Label is a 2-column Yes/No join |
| Local schemas vs SynPUF layout | This repo + CMS codebook | — | local / CMS | **Primary** | Schema match; ID remap |
| Experiment 0 result | This repo | 2026-08-16 | `docs/EXPERIMENT_0_RESULT.md` | **Primary** | Volume predicts the flag |
| Sneha 2022 ISU creative component | Iowa State | 2022 | https://dr.lib.iastate.edu/handle/20.500.12876/105342 | Secondary | Calls the Kaggle table a synthetic dataset; not a label rule |
| Hamid et al. 2024 *PeerJ Comput Sci* | Peer-reviewed | 2024 | PMC11046758 | Secondary | DE-SynPUF used **without** Kaggle PotentialFraud; labels via other methods |
| Project `data/README.md` | This repo | committed | local | Secondary | Educational; not real insurer PHI |

Blog/Medium posts were inspected and **not** used as provenance authorities.

---

## 22. Scope-phase integrity

- Experiment 1 was **not** executed.
- No Experiment 1 model was trained.
- No Experiment 1 AUROC/AUPRC was produced.
- Families were defined by feature construction semantics and leakage chronology.
- `PotentialFraud` origin is UNKNOWN; construction gate UNRESOLVED.
- DE-SynPUF identity is schema-level, not checksum-level.
- F0–F3 column lists are complete and frozen.
- Gate B1 is numerical.
- Raw data and `src/` were not modified.

---

*End of Experiment 1 frozen scope.*
