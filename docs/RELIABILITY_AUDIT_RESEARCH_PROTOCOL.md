# Frozen Research Protocol

**Project owner:** Allen / Ao Xu
**Protocol status:** PRE-EXPERIMENT
**Protocol date:** 2026-08-16
**Primary paper type:** Benchmark / measurement / reliability audit
**Working title:** What Do Public Provider-Risk Benchmarks Actually Measure? A Reliability Audit of Volume Confounding, Label Provenance, and Temporal Validity
**Primary research question:** To what extent do commonly used public provider-risk benchmarks measure volume, constructed or proxy labels, and evaluation artifacts rather than independently evidenced fraud-related signal?
**Primary contribution if supported:** A measurement result showing that published-style performance on a widely used provider-risk benchmark is largely recoverable from simple volume/reimbursement rankers, that label semantics do not support a fraud-detection claim, and that conventional random-split scores do not transfer to a leak-resistant future-exclusion proxy.
**Primary falsification condition:** If, on the official Kaggle 80/20 seed-42 test split, the predeclared volume ranker is more than 0.050 AUROC below the full model **and** recovers less than 90% of the full-model AUROC, the volume-confounding headline is rejected.
**LLM disposition:** REMOVE COMPLETELY from the scientific core
**Original 0.95 AUC status:** Reproducible committed test-set number (RF AUROC 0.9526) under a leaky random split; not interpretable as fraud-detection performance
**LEIE status:** PROXY for enforcement-visible exclusion, not fraud ground truth
**Next experiment:** Experiment 0 — same official split, full model vs predeclared `total_reimbursed` ranker

**Conditional stronger title (NOT to be used unless Gates A and D pass and H1 is supported):**
Public Benchmarks Mislead Provider-Risk Research: A Reliability Audit of Volume Confounding, Label Provenance, and Temporal Validity

This protocol is executable. A negative result is a valid scientific outcome. No result in this document is a paper finding except independently recomputed forensic metadata, which are labeled as such.

---

## 0. Binding decisions

These decisions are frozen. They are not to be reopened after Experiment 0 unless a Gate explicitly requires a documented pivot.

1. The paper is a **reliability / measurement audit**, not a fraud detector and not a methods paper on calibration, abstention, or GenAI.
2. The word **fraud** is not used as a label name, model-output name, or abstract claim unless the underlying documentation is an adjudicated fraud outcome. It is not, on any current table.
3. **LEIE** is named **provider exclusion** (or enforcement-visible exclusion). It is a proxy.
4. **CMS Nursing Home** constructed flags are named **quality/enforcement proxy**. They are not FWA labels.
5. **Kaggle `PotentialFraud`** is named **benchmark-supplied provider flag**. Origin is undocumented.
6. Calibration, selective prediction, conformal methods, and review-budget allocation are **Contribution 4 only**. A null result is acceptable and expected.
7. The LLM / RAG / GenAI stack is **out of the paper**.
8. Deep learning will not be added to inflate tables.
9. No claim may be upgraded from UNTESTED to proven by informal inspection after seeing results.
10. Experiment 0 can kill the volume headline. If it does, the project follows Gate A-fail, not a silent rewrite.

---

# 1. Audit reconciliation

Two prior documents were treated as claims, not authority:

- Grok: `docs/PHD_PAPERABILITY_AUDIT.md` — verdict **GO BUT REBUILD** around calibration-aware selective prediction.
- DeepSeek: `docs/PHD_PAPERABILITY_RED_TEAM.md` — verdict **PIVOT** to a reliability audit.

This protocol independently re-read code, recomputed committed-table statistics, inspected raw schemas, and checked external documentation. Neither audit is adopted wholesale.

| # | Issue | Classification | Resolution |
|---|---|---|---|
| 1 | 0.95 AUC validity | **AGREEMENT** | Committed `outputs/reports/model_metrics.json` records RF `roc_auc` 0.9526 on an 80/20 stratified random split, seed 42, `provider_modeling_table.csv`. The number is a real sklearn test-set statistic. It is **not** a valid fraud-detection result. `executive_summary.md` / `resume_bullets.md` 0.9535 is a stale artifact. **Paper must cite one frozen run.** |
| 2 | Volume confounding | **AGREEMENT** | Independently recomputed: r(`total_reimbursed`, flag)=0.576; claim-count quintile flag rates 0.8% → 3.3% → 5.2% → 10.0% → 27.8%; reimbursement quintile flag rates 0.18% → 0.37% → 0.74% → 5.6% → **39.8%**. |
| 3 | Single-column AUC ≈ 0.9375 | **DEEPSEEK STRONGER** (verified, with a split caveat) | Independently recomputed **full-table** rank AUROC(`total_reimbursed`)=**0.9375**. This is **not** the same protocol as RF 0.9526 (test-set). An approximate 80/20 seed-42 split gave test AUROC(`total_reimbursed`)≈0.9513. Experiment 0 must compare both on the **exact sklearn split**. Do not publish 0.9375 vs 0.9526 as a paired test-set gap. |
| 4 | Dataset provenance | **DEEPSEEK STRONGER**, not fully proven | Raw columns match the CMS 2008–2010 claims / DE-SynPUF *layout* (11 `ChronicCond_*` including the CMS misspelling `Osteoporasis`; `NoOfMonths_PartACov/PartBCov`; `IPAnnualReimbursementAmt`; Race codes 1/2/3/5; 2008–2009 window). Official DE-SynPUF uses `DESYNPUF_ID` and facility `PRVDR_NUM`. Kaggle uses remapped `BeneID`, invented `PRVxxxxx` / `PHYxxxxx`, and an added label. **Allowed now:** “schema-consistent with CMS DE-SynPUF / Medicare claims PUF, identifiers remapped, label added.” **Not allowed now:** “this file is a named official DE-SynPUF sample” (no checksum). Provenance matching is P0 work. |
| 5 | Synthetic-data status | **DEEPSEEK STRONGER** on the hypothesis; **REQUIRES** documentary/checksum work to assert identity | DE-SynPUF is synthetic by CMS definition. Kaggle is a remapped derivative plus undocumented labels. Project-local `synthetic_data_generation.py` is a separate demo and is **not** the headline table. |
| 6 | Label construction | **REQUIRES EXPERIMENT** | DeepSeek’s “almost certainly constructed from volume” is the most parsimonious hypothesis, not a proof. No uploader rule is documented. Protocol treats construction as H1-adjacent, not as a fact. |
| 7 | Target leakage | **AGREEMENT**, DeepSeek added one leak Grok missed | Graph-on-full-data; full-table percentiles/z-scores; CMS ratings→enforcement circularity. **Additional verified leak:** `modeling.py` imputes with the **full-table** median **before** splitting. |
| 8 | Temporal leakage / invalid temporal split | **AGREEMENT** | Median-date cut inside 366 days. Train mean claims 122.9 vs test 23.1; train flag rate 10.9% vs test 2.9%. This is right-truncation, not year-forward evaluation. |
| 9 | CMS usefulness | **AGREEMENT** | Real facilities, circular quality/enforcement task. Usable only as a named proxy-label contrast. |
| 10 | LEIE semantics | **AGREEMENT**; DeepSeek’s legal taxonomy is the one to freeze | LEIE is exclusion under §1128, mixing fraud convictions, license actions (~40% `1128b4`), loan defaults (`1128b14`), abuse, drugs. **Proxy only.** |
| 11 | Calibration as contribution | **DEEPSEEK STRONGER** | Established method. Keep as secondary instrumentation / Contribution 4. |
| 12 | Selective prediction as contribution | **DEEPSEEK STRONGER** | Occupied method cell (L2D, reject option, conformal). Keep as a compact downstream experiment whose **null is allowed**. |
| 13 | Cost-sensitive review allocation | **DEEPSEEK STRONGER** | Elkan 2001; Mao/Alves et al. 2024 TMLR / arXiv:2403.06906 (cost-sensitive deferral with workload constraints). No public authoritative C_FN/C_FP. Sweep, do not pick 10×. |
| 14 | LLM role | **DEEPSEEK STRONGER** | Cosmetic; verbatim few-shot copy in `review_PRV51560_llm.txt`. **REMOVE COMPLETELY.** |
| 15 | 35% vs 40% reuse | **DEEPSEEK STRONGER** for this paper | Measurement paper reuses pipelines, tables, PSI, calibration plots, threshold machinery. Frozen estimate: **40%**. |
| 16 | Stevens faculty fit | **AGREEMENT** | Yue Ning primary; Chen secondary; Zhang only if GenAI remains (it will not). Feng Mai has left Stevens. |
| 17 | GO BUT REBUILD vs PIVOT | **DEEPSEEK STRONGER** | Flagship is the measurement audit (Grok Paper 2). Grok Paper 1 is demoted to Contribution 4. Verdict adopted: **PIVOT**, not GO-BUT-REBUILD-as-decision-systems. |

**Grok errors to drop:** treating Kaggle as a usable “real Medicare-style” detection benchmark; treating calibration+abstention+cost as the open cell; keeping a GenAI side paper in the main program.

**DeepSeek errors to drop:** CMS metrics vs table inconsistency (independently **not** found: committed table has 3,315 flags, 22.55%, matching `cms_ltc_metrics.json`); asserting label construction as fact; comparing full-table 0.9375 to test-set 0.9526 as if they were the same protocol; claiming Kaggle **is** a named official DE-SynPUF sample without a checksum.

---

# 2. Dataset provenance

## 2.1 Provenance table

| Dataset | Original source | Real / synthetic | Unit | Time | Label | Label origin | Known limitations | Allowed claim |
|---|---|---|---|---|---|---|---|---|
| Kaggle Healthcare Provider Fraud (Train) | Kaggle `rohitrox/healthcare-provider-fraud-detection-analysis`, CC0; schema consistent with CMS 2008–2010 DE-SynPUF / Medicare claims files | **Synthetic or synthetic-derivative values; remapped IDs; undocumented label** | Provider (`PRVxxxxx`) after claim aggregation | Claim dates 2008-11-27 → 2009-12-31; median-date span 366 days | `PotentialFraud` Yes/No (506/5410 = 9.35%) | Uploader-supplied; **not documented** in Kaggle card, repo, or CMS DE-SynPUF (which has **no** fraud label) | Remapped IDs; 1-year window; volume–label dependence; not SIU/OIG/DOJ | Benchmark-supplied provider-flag prediction on a public educational table |
| CMS DE-SynPUF (official, not in repo as named files) | CMS 2008–2010 Data Entrepreneurs’ Synthetic PUF | Synthetic (CMS-generated from a 5% Medicare sample) | Beneficiary (`DESYNPUF_ID`); claims; facility `PRVDR_NUM` | 2008–2010 | None for fraud | N/A | Synthetic; no PotentialFraud; different ID system | Provenance reference / possible checksum target |
| Medicare Physician & Other Practitioners by Provider (PUF) | CMS data.cms.gov; years exist at least 2013–2024; chronic-condition fields from 2017 | Real public utilization (suppressed small cells) | NPI-year | Calendar year files | None by itself | N/A | Public, lagged, suppressed; not claim-line | Observation-window features for exclusion-risk |
| HHS-OIG LEIE | `oig.hhs.gov` UPDATED.csv (in repo: 83,256 rows, 8,429 NPIs, 1977–2026) | Real federal administrative list | Individual/entity; NPI when present | Snapshot; `EXCLDATE` is the event date | Exclusion under a cited §1128/other code | OIG administrative action | Mixes fraud, license, loans, abuse; current-list survivorship; lag | Future exclusion under specified codes |
| CMS Nursing Home Provider Information | data.cms.gov; 14,699 facilities in repo | Real named facilities | CCN / facility | Cross-section at download | Constructed OR of Abuse Icon, SFF, fines≥5, payment denials≥1 (3,315; 22.55%) | CMS quality/enforcement fields | Features include the inspection scores that generate the flags | Quality/enforcement-proxy prediction |
| Project synthetic claims | `src/synthetic_data_generation.py` | Fully simulated | Claim | 2022–2023 generated | Hidden-intent Bernoulli | Author-written generator | Designed to hit AUC 0.82–0.92 | Demo only; **out of paper** |
| Synthetic policy / claim notes | `data/documents/policy_rules.txt`, `claim_*.txt` | Simulated text | Document | N/A | None | Author-written | Not real notes or manuals | Out of paper |
| Synthetic analyst feedback | `src/feedback_loop.py` | Simulated dispositions from the benchmark flag | Provider | Fake dates | Recycled `PotentialFraud` | 75% match + noise | Circular | Out of paper |

## 2.2 What is observed / constructed / simulated / proxy / ground truth

### Kaggle Train tables

- **Observed in the files:** claim-like rows, beneficiary-like rows, a provider ID, a Yes/No flag.
- **Constructed:** provider-level features (`src/provider_feature_engineering.py`); graph features (`src/graph_features.py`); full-table percentiles and z-scores; `unique_beneficiaries` as IP-unique **+** OP-unique (not a set union).
- **Simulated or remapped:** beneficiary/provider/physician identifiers are not official CMS IDs; values are schema-consistent with DE-SynPUF (synthetic).
- **Proxy:** the flag, if it means anything, is at best “uploader-defined potential fraud.”
- **Ground truth:** **none.**

### Medicare PUF × LEIE (to be built)

- **Observed:** real NPI-year utilization; real OIG exclusion records with `EXCLTYPE` and `EXCLDATE`.
- **Constructed:** join key, observation window, horizon label, feature ratios.
- **Simulated:** nothing, if PUF and LEIE are used as published.
- **Proxy:** “exclusion of specified types in (t, t+k].”
- **Ground truth:** exclusion event — **not** fraud incidence.

### CMS Nursing Home

- **Observed:** real facility attributes and CMS quality/enforcement fields.
- **Constructed:** the OR-flag used as `flagged`.
- **Simulated:** nothing.
- **Proxy:** contemporaneous quality/enforcement.
- **Ground truth for FWA:** **none.** Circularity if inspection scores predict inspection-derived flags.

## 2.3 Provenance work still required (P0, not Experiment 0)

1. Column-by-column map of Kaggle names → DE-SynPUF / ResDAC names.
2. Attempt a statistical fingerprint (date range, n beneficiaries 138,556, chronic-code coding 1=yes/2=no, Race {1,2,3,5}) against published DE-SynPUF sample sizes. **Do not force a match.**
3. Record acquisition URLs, access dates, and SHA-256 of every raw file in `data_manifest/`.
4. Document that official DE-SynPUF has **no** `PotentialFraud` column.

Until that appendix exists, the paper says “public educational benchmark whose schema is consistent with CMS DE-SynPUF,” not “we analyzed official DE-SynPUF.”

---

# 3. Label semantics

| Code | Name | Definition used in this project | Present now? |
|---|---|---|---|
| L0 | Confirmed fraud | Adjudicated SIU / criminal / civil fraud finding on the billed services | **No** |
| L1 | Suspected FWA | Investigator-opened case or payer special-investigation flag | **No** |
| L2 | Provider exclusion | OIG LEIE record with `EXCLDATE` in a future window and an allowed `EXCLTYPE` | **Yes, if rebuilt with dates and filters** |
| L3 | Enforcement action | CMS payment denial, CMP, or similar contemporaneous action | CMS NH denials/fines are L3, mixed into a constructed OR |
| L4 | Anomalous billing | Statistical outlier relative to peers | Not a label; some features are L4-like |
| L5 | Synthetic / benchmark-supplied flag | `PotentialFraud` on the Kaggle table | **Yes** |
| L6 | Quality proxy | CMS star ratings, SFF, abuse icon, deficiency scores | **Yes**, as CMS NH features and as the constructed flag |

**Do not collapse L2, L5, and L6 into “fraud.”**

---

# 4. Allowed claims (claim-permission matrix)

| Label in use | Claim fraud detection? | Claim FWA detection? | Claim provider-risk / benchmark-flag prediction? | Claim exclusion prediction? | Claim quality/enforcement prediction? |
|---|---:|---:|---:|---:|---:|
| Kaggle `PotentialFraud` (L5) | **No** | **No** | **Yes**, as benchmark-flag prediction | No | No |
| LEIE any-code, any-date, same-year billing (current repo) | **No** | **No** | Weak, methodologically invalid | **No** (chronology broken) | No |
| LEIE primary codes, `EXCLDATE` in (t, t+k], features through t (to be built) | **No** | **No** | Yes, as enforcement-risk | **Yes**, as specified-code exclusion | No |
| CMS NH constructed OR (L3+L6) | **No** | **No** | No | No | **Yes**, with leakage disclosed |
| Project synthetic `fraud_label` | **No** | **No** | Demo only | No | No |

**Forbidden sentences**

- “We detect healthcare fraud.”
- “Real LTC FWA labels.”
- “LEIE ground-truth fraud.”
- “Human-in-the-loop learning” (feedback is synthetic).
- “Evidence-grounded GenAI.”

**Permitted sentences (if experiments support them)**

- “On this public benchmark, a reimbursement ranker recovers most of the full-model AUROC.”
- “We predict future OIG exclusion under codes {…} using prior-year public utilization.”
- “Random-split scores on the benchmark do not describe year-forward exclusion ranking.”

---

# 5. Research questions

## Primary RQ

To what extent do commonly used public provider-risk benchmarks measure volume, constructed or proxy labels, and evaluation artifacts rather than independently evidenced fraud-related signal?

## Secondary RQs (at most three)

**RQ2.** How much apparent ranking performance remains after controlling for predeclared provider-volume baselines and removing leak-prone features?

**RQ3.** How much ranking performance survives under a leak-resistant year-forward exclusion-proxy protocol on Medicare PUF × LEIE?

**RQ4 (subordinate).** After artifacts are removed, do calibration or selective/conformal allocation methods improve review-budget performance beyond highest-risk-first ranking?

RQ4 cannot become the title unless H5 is rejected (i.e., sophisticated policies win robustly).

---

# 6. Hypotheses (pre-registered)

All comparisons use the protocol in §11–12. Thresholds will not be moved after seeing results.

### H1 — Volume benchmark hypothesis

On the **official Kaggle random split** (80/20, `random_state=42`, stratify on the benchmark flag):

Let \(A_V\) = test AUROC of the **predeclared** ranker `total_reimbursed` (B1).
Let \(A_F\) = test AUROC of the full model (B6) trained with the **current** (leaky) feature set, same split.

**H1 is supported if either holds:**

- **H1-rel:** \(A_V / A_F \ge 0.95\)
- **H1-abs:** \(A_F - A_V \le 0.030\)

**Justification.** 0.030 AUROC is larger than typical sampling noise on n≈1,082 with ≈101 positives (order 0.01–0.02) and still fails if a non-volume model is doing real work. Relative 95% recovery is the complementary “almost all of the headline number” statement.

“Large proportion” is defined **only** by H1-rel / H1-abs. Informal language is not a criterion.

### H2 — Leak-free degradation hypothesis

Let \(A_{LF}\) be test AUROC of B4/B5/B6 trained on **leak-free** features (train-only imputation, train-only percentiles, no full-graph features; see §8 and §20).

**H2 is supported if** \(A_F - A_{LF} \ge 0.020\).

“Material” = 0.020 AUROC on the same official split.

### H3 — External / proxy validity hypothesis

Define lift \(L = \mathrm{AUPRC} / \pi\) where \(\pi\) is test prevalence.

Let \(L_K\) be lift of the best leak-free model on the Kaggle official test split.
Let \(L_E\) be lift of the same model class on the **pooled** year-forward LEIE primary-label test (Cohorts A–C, §9).

**H3 is supported if** \(L_K / L_E \ge 3\), **or** if the LEIE model’s AUPRC 95% CI lower bound is \(\le 2\pi\) (near-prevalence ranking).

Primary metric on LEIE is **AUPRC**, not AUROC.

### H4 — Temporal inflation hypothesis

On Kaggle, let \(A_{rand}\) be official random-split AUROC and \(A_{med}\) the current median-date split AUROC, both leak-free.

This comparison is **diagnostic only** (the median-date split is known to be truncation). The **confirmatory** H4 is on PUF×LEIE:

Let \(A_{rand}^{E}\) be AUROC (secondary) / AUPRC (primary) under a random split of pooled NPI-years.
Let \(A_{fwd}^{E}\) be the same metric under the year-forward protocol.

**H4 is supported if** \(A_{rand}^{E} - A_{fwd}^{E}\) exceeds the paired-bootstrap 95% CI exclusion of 0 on the primary metric (AUPRC).

### H5 — Decision-complexity hypothesis (null allowed)

On the leak-free LEIE year-forward test, at budgets \(b \in \{1\%, 2\%, 5\%\}\):

Let \(P_{top}\) = precision@b of highest-risk-first using raw scores.
Let \(P_{alt}\) = the best of calibrated-threshold, two-threshold selective, or conformal/selective method at the same b.

**H5 (null) is supported if** \(P_{alt} - P_{top}\) is within paired-bootstrap 95% CI of 0 at **all three** budgets.

H5 is **rejected** (sophisticated methods win) only if \(P_{alt} - P_{top}\) is positive and CI-excludes 0 at **at least two** of the three budgets.

Expected cost is reported as sensitivity, not as the H5 decider, because C_FN/C_FP is ungrounded (§13).

---

# 7. Baseline ladder

Frozen order. Every Kaggle table in the paper includes B0–B6. B7–B8 appear only in the RQ4 block.

| ID | Name | Specification | Selection rule |
|---|---|---|---|
| **B0** | Random ranking | Uniform random scores; AUROC 0.5; AUPRC = π | None |
| **B1** | Predeclared volume ranker | Score = `total_reimbursed` (higher = more positive). **Not fit.** | Predeclared. Not chosen on test. |
| **B2** | Best single feature | Among numeric candidates listed in §8, pick the feature with highest **train** AUROC; evaluate that frozen feature on test | Train only |
| **B3** | Transparent linear | L2-regularized logistic regression, `class_weight=balanced`, features standardized with train mean/std only | C selected on validation AUROC (Kaggle) or AUPRC (LEIE) |
| **B4** | Random Forest | n_estimators=200, max_depth=12, class_weight=balanced, random_state=42 (repo default) | No extra search in Experiment 0 |
| **B5** | Gradient boosting | sklearn `GradientBoostingClassifier` n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42 (repo default when XGB absent) | Same |
| **B6** | Current strongest repo model | The class selected by **test PR-AUC** in the committed run is RF. For Experiment 0, B6 is **RF with repo hyperparameters**, same official split | Do not retune for Experiment 0 |
| **B7** | Calibrated B6 | Platt and isotonic, each fit on a **validation** fold only | RQ4 only |
| **B8** | Conformal / selective | Split-conformal or a simple two-threshold rule on validation-calibrated scores; no new architecture | RQ4 only |

**Not in the ladder:** Isolation Forest (optional appendix ranker), XGBoost unless already importable and then it replaces B5, any LLM, any deep net.

**B1 is the headline volume baseline.** B2 exists so that if some other single column beats reimbursement on train, that fact is reported rather than hidden.

---

# 8. Feature families and volume-confounding test

## 8.1 Frozen taxonomy (Kaggle provider table)

| Family | Columns | Role |
|---|---|---|
| **F_SIZE** | `total_claims`, `inpatient_claim_count`, `outpatient_claim_count`, `unique_beneficiaries`, `unique_attending_physicians`, `unique_operating_physicians`, `unique_other_physicians` | Size |
| **F_REVENUE** | `total_reimbursed`, `total_inpatient_reimbursed`, `total_outpatient_reimbursed`, `total_deductible_amount`, `total_ip_deductible`, `total_op_deductible` | Dollar volume |
| **F_VOLUME** | F_SIZE ∪ F_REVENUE | **Predeclared volume family** |
| **F_INTENSITY** | `avg_reimbursed_per_claim`, `avg_ip_reimbursed_per_claim`, `avg_op_reimbursed_per_claim`, `reimbursement_per_beneficiary`, `claim_frequency_per_beneficiary`, `inpatient_ratio`, `inpatient_reimbursement_share` | Per-unit intensity |
| **F_CLINICAL** | `avg_chronic_conditions`, `avg_admission_duration`, `max_admission_duration`, `diagnosis_code_diversity`, `procedure_code_diversity` | Mix / duration / codes |
| **F_ANOMALY_LEAKY** | `provider_volume_percentile`, `reimbursement_outlier_score` | Full-table derived; leak-prone |
| **F_GRAPH_LEAKY** | `beneficiary_sharing_rate`, `avg_co_provider_count`, `physician_sharing_rate`, `provider_clustering_coefficient`, `provider_pagerank` | Full-graph; leak-prone |
| **F_LEAK_PRONE** | F_ANOMALY_LEAKY ∪ F_GRAPH_LEAKY | Removed in leak-free runs |
| IDs / split-only | `Provider`, `median_claim_date`, `PotentialFraud` | Never features |

**Volume**, for this protocol, means **F_VOLUME**. The single-column B1 is `total_reimbursed` inside F_REVENUE.

Part B feature families (when built) analogously:

- F_SIZE: `Tot_Srvcs`, `Tot_Benes`, `Tot_HCPCS_Cds`
- F_REVENUE: `Tot_Sbmtd_Chrg`, `Tot_Mdcr_Alowd_Amt`, `Tot_Mdcr_Pymt_Amt`, `Tot_Mdcr_Stdzd_Amt`
- F_INTENSITY: `pymt_per_bene`, `svcs_per_bene`, `hcpcs_per_bene`, `alwd_to_sbmtd`
- F_PANEL: age/race/dual/chronic-condition percentages, `Bene_Avg_Risk_Scre`
- F_TYPE: provider-type and entity-code dummies

## 8.2 Decisive volume experiment (primary)

Compare, **same official Kaggle split**, B3/B4 as needed:

1. B1 `total_reimbursed` only
2. F_VOLUME only (no intensity, clinical, leak-prone)
3. Non-volume only = F_INTENSITY ∪ F_CLINICAL (no F_VOLUME, no F_LEAK_PRONE)
4. F_VOLUME ∪ F_INTENSITY ∪ F_CLINICAL (leak-free full)
5. Current leaky full set (B6, Experiment 0 reference)

**Primary contrast for the volume headline:** (1) vs (5) under H1; then (3) vs (4) to see whether non-volume features add residual ranking value.

## 8.3 Robustness (not primary)

- **Within-volume-band AUROC:** quintiles of `total_reimbursed` defined on **train**, applied to test; report flag rate and model AUROC inside each band. This is the main robustness check.
- Reweighting / matching on volume: secondary.
- Residualization of features on `log1p(total_reimbursed)`: optional, easily over-interpreted; appendix only.

Do not residualize the label.

---

# 9. Temporal / LEIE protocol

## 9.1 What is **not** a temporal protocol

The repo’s median-`ClaimStartDt` 80/20 cut. It may appear only as a **worked example of truncation bias**, never as the confirmatory temporal result.

Kaggle cannot support year-forward evaluation. One 366-day window, no future label.

## 9.2 Confirmatory task (to be built)

\[
\text{features observed in calendar year } t \quad\rightarrow\quad
\text{new qualifying exclusion with } \mathrm{EXCLDATE}\in (t, t+k]
\]

Not: current-year billing → historical or undated exclusion.

## 9.3 Frozen windows

| Element | Primary | Sensitivity |
|---|---|---|
| Observation window | Medicare Physician & Other Practitioners **by Provider**, calendar year \(t\) only | \(t\) plus \(t-1\) if both exist |
| Prediction horizon \(k\) | 12 months: exclusion year \(t+1\) | 24 months: \(t+1\) or \(t+2\) |
| Washout | 0 days | 90 days after 31 Dec of year \(t\) |
| Feature as-of date | 31 December of year \(t\) | — |
| Previously excluded | Drop if any LEIE `EXCLDATE` \(\le\) 31 Dec of year \(t\) | Also drop if `REINDATE` in observation year |
| Negatives | NPI present in year-\(t\) PUF, not dropped, no qualifying `EXCLDATE` in the horizon | — |
| Linkage | `Rndrng_NPI` = LEIE `NPI` (10-digit, exclude `0000000000`) | — |
| Duplicates | One row per NPI-year | — |
| Missing NPI on LEIE | Cannot be a positive; remain eligible negatives if in PUF | Report count |
| Retroactive revisions | Use a dated LEIE snapshot; record download date | Do not “fix” labels with later snapshots mid-study |
| Small-cell suppression | Keep CMS-suppressed numeric fields as missing; impute with **train-year** medians only | — |

## 9.4 Three predeclared cohorts (dates verified as file years that exist on data.cms.gov; **positive counts unknown until download**)

PUF “by Provider” files exist for multiple calendar years from 2013 through at least 2024. Chronic-condition columns exist from 2017 forward. Therefore:

| Cohort | Observation year \(t\) | Horizon (primary, 12 months) | Role |
|---|---|---|---|
| **A** | 2018 | 2019 | Temporal replicate |
| **B** | 2020 | 2021 | Temporal replicate (includes COVID-era utilization) |
| **C** | 2022 | 2023 | Temporal replicate |

**Do not invent a 2025 test year** until a 2024 PUF and a LEIE snapshot covering 2025 exclusions are both in the manifest.

If a cohort has fewer than 20 primary-filter positives, it is not reported alone; it is folded into the pooled estimate and listed as underpowered.

**Pooled confirmatory sample:** concatenate A+B+C test labels with models trained only on **earlier** observation years (train on A when testing B; train on A+B when testing C). Cohort A may use a random 70/30 **within-year** split solely to have a first temporal holdout, or be used only as training for B and C. **Preferred:** A trains B; A+B train C; C is the headline forward test; A and B are reported as rolling checks.

## 9.5 Kaggle “temporal” object (diagnostic)

Recompute leak-free models on the repo median-date split **only** to show truncation (volume mean 123 vs 23). Label the figure “not a future-period test.”

---

# 10. LEIE protocol

## 10.1 What we predict (mandatory wording)

> We predict whether a billing NPI present in year-\(t\) public utilization receives a **new OIG exclusion of a pre-specified type** with `EXCLDATE` in \((t, t+k]\).

We do **not** predict fraud, FWA, or “true” misconduct.

## 10.2 Primary `EXCLTYPE` set

Frozen **primary** (billing-program-integrity-relevant):

| Code | Meaning | In primary? |
|---|---|---|
| `1128a1` | Conviction of program-related crimes | **Yes** |
| `1128a3` | Felony health-care-fraud conviction | **Yes** |
| `1128b1` | Misdemeanor health-care fraud | **Yes** |
| `1128b7` | Kickbacks / prohibited activities | **Yes** |
| `1128Aa` | Civil money penalty / false claims | **Yes** |

**Excluded from primary**

| Code | Why excluded |
|---|---|
| `1128a2` | Patient abuse/neglect, not billing fraud |
| `1128a4` | Controlled-substance felony |
| `1128b3` | Controlled-substance misdemeanor |
| `1128b4` | License revocation (~40% of LEIE); not a fraud finding |
| `1128b5` | Other-agency exclusion |
| `1128b6` | Excessive charges / unnecessary services (borderline; sensitivity only) |
| `1128b8` | Non-program fraud conviction |
| `1128b14` | Health-education loan default |
| `1156` | QIO quality-of-care |
| `BRCH SA`, `BRCH CIA`, others | Sparse / non-standard |

Normalize `EXCLTYPE` by stripping whitespace and case-folding (`1128a1` vs `1128A1`).

## 10.3 Sensitivity labels (predeclared)

- **S-MAND:** all `1128a1`–`1128a4` (Bauder-style mandatory-only)
- **S-PLUS-LIC:** primary ∪ `1128b4`
- **S-PLUS-UNNEC:** primary ∪ `1128b6`
- **S-ANY:** any LEIE code

Primary analysis uses **primary** only. Sensitivities go in Table 5.

## 10.4 Current-repo LEIE usage (invalid for confirmatory claims)

`medicare_partb_pipeline.py` sets `excluded_for_fraud = NPI ∈ current LEIE` with **no** type filter and **no** `EXCLDATE` window, using **2023** billing. That object is a **negative example** in the label-audit section, not a result.

LTC-only 25-positive slice is **underpowered** and is not a confirmatory test set.

---

# 11. Metrics

## 11.1 Primary metric by table

| Table | Prevalence | Primary ranking metric | Secondary ranking | Probability quality |
|---|---|---|---|---|
| Kaggle benchmark flag | 9.35% | **AUROC** (H1/H2) | AUPRC, recall@5%, precision@5% | Brier, ECE (secondary) |
| PUF × LEIE primary | ≪1% | **AUPRC** (H3/H4/H5) | AUROC, recall@1%, recall@2%, precision@k | Brier/ECE **only if** evaluation positives ≥ 200 |
| CMS NH quality/enforcement | 22.55% | AUROC (contrast only) | AUPRC | Optional |

## 11.2 Calibration metrics (secondary)

- Brier score
- Log loss
- Reliability diagram
- Calibration slope and intercept (logistic of y on logit(p̂), validation-fit p̂)
- ECE: **15 equal-width bins** as default; **equal-mass 10-bin** as companion. Both reported. Do not shop bins.

## 11.3 Decision metrics (RQ4)

At each budget \(b\):

- Precision@b, recall@b among reviewed
- Automated error among the unreviewed (if a two-threshold policy auto-clears)
- Expected cost on the predeclared cost grid (sensitivity)

---

# 12. Statistical analysis plan

**Resampling unit:** provider (Kaggle) or NPI (PUF). **Do not** bootstrap claim rows.

**Confidence intervals:** 1,000 bootstrap resamples of the **test** units; percentile 95% CI. For paired model differences, resample test units once and compute \(\Delta\) inside each replicate.

**Official Kaggle split:** `sklearn.model_selection.train_test_split(..., test_size=0.2, random_state=42, stratify=y)`. This is the only split that may be compared to committed 0.9526.

**Validation fold (needed for B3 C, B7, B8):** from **train** only, 80/20 stratified, `random_state=42`. Test remains untouched.

**Multiple comparisons:** H1–H5 are the family. Report all; do not Bonferroni-kill H1. Exploratory subgroups (state, specialty) are descriptive; no p<0.05 claims there.

**Subgroups:** Kaggle — reimbursement quintile (train-defined). LEIE — specialty / entity code if cell positives ≥ 20.

**Missingness:** train-only median imputation; report missingness table.

**Seeds:** `RANDOM_SEED = 42` for Experiment 0. Later robustness: {0, 1, 42}.

**DeLong / permutation:** optional companion for H1 on Kaggle; bootstrap \(\Delta\) is the pre-registered test.

**Power (Gate C):**

- Kaggle H1: n=5,410, 506 positives — adequate for AUROC contrasts of size 0.03.
- LEIE confirmatory ranking: require **≥100** primary-filter positives in the pooled evaluation set.
- Per-cohort reporting: **≥20** positives.
- ECE / selective-coverage curves on LEIE: require **≥200** positives; otherwise omit and say so.

---

# 13. Falsification tests

Thresholds are frozen.

### F1 — Volume headline dies

If on the official Kaggle test split:

\[
A_F - A_V > 0.050 \quad\text{and}\quad A_V / A_F < 0.90
\]

then H1 is rejected. The paper **cannot** lead with “the benchmark is a volume ranker.”

### F2 — Evaluation-inflation dies

If leak-free year-forward AUPRC on PUF×LEIE is within bootstrap noise of leak-free random-split AUPRC on the same pooled rows (H4 fails), the “random splits inflate” confirmatory claim is rejected. Kaggle truncation may still be shown as a cautionary figure.

### F3 — External-validity critique dies

If H3 fails (\(L_K / L_E < 3\) **and** LEIE AUPRC lower CI \(> 2\pi\)), models that work on the benchmark also work on the exclusion proxy. The “benchmark does not transfer” claim is rejected.

### F4 — Decision-complexity null dies

If H5 is rejected (sophisticated policies beat top-k at ≥2 of {1%,2%,5%} budgets), Contribution 4 becomes a positive result and may be promoted in the discussion — **not** the title unless Gates A and D still hold.

### F5 — Provenance overclaim

If P0 fails to support DE-SynPUF identity, the paper must **not** say “this is DE-SynPUF.” Schema-consistency remains allowed.

---

# 14. Go / pivot / kill gates

## GATE A — Benchmark artifact confirmed

**Pass if** H1 is supported on Experiment 0 (official split, B1 vs B6).

## GATE B — External temporal evaluation feasible

**Pass if all hold:**

1. At least two calendar-year PUF “by Provider” files and one dated LEIE snapshot are in the manifest with checksums.
2. NPI join runs.
3. After primary-filter and prior-exclusion drop, **pooled** positives ≥ 100 **or** (positives ≥ 50 **and** the paper restricts LEIE claims to descriptive ranking with wide CIs).
4. At least **two** of Cohorts A/B/C are reportable (≥20 positives) **or** a documented pooled-only design is used.

## GATE C — Statistical power

**Pass if** Gate A’s Kaggle contrast has bootstrap CIs, and any LEIE claim matches the power rules in §12.

## GATE D — Contribution survives prior-art review

**Pass if** a structured related-work pass (already started in §15) finds **no** published paper that already reports a volume-only / single-reimbursement AUROC next to full-model AUROC on **this Kaggle table** **and** a year-forward LEIE audit under a named exclusion-code filter.

A paper that only rediscovers “imbalance matters” or “use AUPRC” fails Gate D.

### Decision rules

| Gates | Action |
|---|---|
| **A + B + D** | Full reliability-audit paper (RQ1–RQ3; RQ4 compact). |
| **A + D, B fails** | **Narrower** paper: Kaggle/public-benchmark audit only. No exclusion-generalization claim. Title stays the working title minus “temporal validity.” |
| **A fails, B+D pass** | **Pivot:** drop the volume headline. Paper becomes a label-provenance + year-forward exclusion-benchmark paper. New H1 is not rewritten as if it passed. |
| **A fails and B fails** | **KILL** this paper. Remaining assets are portfolio engineering, not a manuscript. |
| **D fails** | **KILL** even if A/B pass; do not publish a rediscovery. |
| **A and D fail** | **KILL** and redirect Allen off this repo-as-paper. |

Gates are evaluated after Experiment 0 (A), after PUF ingest (B/C), and after a written prior-art memo (D). D can be scored now as **provisionally pass**: student blogs note volume differences, but no located peer-reviewed measurement paper reports the 0.9375-style single-column result plus a formal leak-free/LEIE protocol. **Final D is re-checked before submission.**

---

# 15. Expected figures and tables

| Item | Content | Status |
|---|---|---|
| **Figure 1** | Provenance / label-ontology diagram (L5 vs L2 vs L6) | PRIMARY |
| **Figure 2** | Full model vs B1 `total_reimbursed` (AUROC/AUPRC, official split) | PRIMARY |
| **Figure 3** | Performance and flag rate within train-defined reimbursement quintiles | PRIMARY |
| **Figure 4** | Random split vs median-date (diagnostic) and vs year-forward LEIE | PRIMARY |
| **Figure 5** | Cross-label: Kaggle lift vs LEIE lift vs CMS-NH (labeled as different tasks) | PRIMARY |
| **Figure 6** | Review-budget curves: random / top-k / calibrated / selective | SECONDARY (RQ4) |
| **Table 1** | Dataset characteristics and allowed claims | PRIMARY |
| **Table 2** | Baseline ladder B0–B6 | PRIMARY |
| **Table 3** | Feature-family ablations | PRIMARY |
| **Table 4** | Temporal cohort results (or “not reportable”) | PRIMARY if Gate B |
| **Table 5** | LEIE code sensitivities, cost/budget grid, leak-free vs leaky | SECONDARY |
| Reliability diagrams | Secondary | SECONDARY |
| LLM screenshot | **Not included** | FORBIDDEN |

Every figure is generated from `results/` JSON. No hand edits.

---

# 16. Reproducibility standard

## 16.1 Proposed layout (do not create in this phase)

```
research/
  configs/
    experiment0.yaml
    kaggle_official_split.yaml
    leie_primary.yaml
  data_manifest/
    raw_files.csv          # path, url, access_date, sha256, n_rows, n_cols
    label_dictionary.md
  src_research/            # new research code; do not silently rewrite src/ production
  experiments/
    exp0_volume_baseline/
    exp1_feature_families/
    exp2_leakfree/
    exp3_leie_forward/
    exp4_review_budget/
  results/
    metrics/               # one JSON per run, schema-stable
    figures/
    tables/
  tests/
    test_no_future_features.py
    test_split_isolation.py
    test_label_filters.py
```

Production `src/`, `app.py`, `README.md`, and `outputs/` remain the portfolio system until a later, separate engineering pass.

## 16.2 Required for any accepted run

- Immutable raw-file checksums
- Provenance URLs and acquisition dates
- Deterministic preprocessing; documented any residual nondeterminism
- Seeds in the config
- Environment lock (`requirements` hash or conda lock) for the research env
- Single command per experiment (e.g. `python -m research.experiments.exp0`)
- Structured JSON metrics; paper numbers have a JSON pointer
- No spreadsheet arithmetic
- Train / validation / test isolation
- Code that fails if a leakage-checklist item is violated

---

# 17. Claim ledger

| Potential paper claim | Evidence required | Status now |
|---|---|---|
| RF test AUROC 0.9526 exists as a committed sklearn number | `model_metrics.json` + `modeling.py` split | **SUPPORTED BY FORENSIC EVIDENCE** (as a computed statistic, not as a scientific finding) |
| `total_reimbursed` full-table rank AUROC is 0.9375 | Independent Mann–Whitney on committed table | **SUPPORTED BY FORENSIC EVIDENCE** (full-table only) |
| Volume ranker explains most of the **test-set** 0.95 | Experiment 0, same split | **UNTESTED** |
| Labels were constructed from volume | Uploader rule or near-deterministic reconstruction | **UNTESTED** (hypothesis only) |
| Kaggle values **are** official DE-SynPUF sample X | Checksum / documented remap | **PARTIALLY SUPPORTED** (schema + window + chronic-code layout) |
| Random splits inflate performance vs valid future tests | Experiment H4 | **UNTESTED** |
| Current median-date split is truncation | Train/test volume and prevalence | **SUPPORTED BY FORENSIC EVIDENCE** |
| Graph/percentile/imputation leakage exists | Source inspection | **SUPPORTED BY FORENSIC EVIDENCE** |
| CMS NH task is circular quality/enforcement | Label code + feature–flag correlations | **SUPPORTED BY FORENSIC EVIDENCE** |
| LEIE is fraud ground truth | — | **NOT ALLOWED** |
| LEIE year-forward ranking is weak | Exp 3 | **UNTESTED** |
| Calibration adds little beyond ranking | Exp 4 / H5 | **UNTESTED** |
| Selective/conformal beats top-k | Exp 4 / F4 | **UNTESTED** |
| LLM adds validated signal | — | **NOT ALLOWED** (no unstructured evidence) |
| We detect fraud / FWA | — | **NOT ALLOWED** |

No main empirical claim starts as proven.

---

# 18. Paper outline

Provisional structure. No polished prose in this phase.

1. **Introduction** — RQ1; why public provider-risk numbers are widely cited; what this paper measures. Evidence: none yet beyond motivation.
2. **Background and benchmark provenance** — DE-SynPUF / Kaggle remap; Bauder–Hancock PUF+LEIE; what those papers claim. Evidence: P0 appendix.
3. **Dataset and label audit** — Table 1; claim-permission matrix; CMS circularity; current-repo LEIE chronology failure. Evidence: forensic + P0.
4. **Research questions** — RQ1–RQ4; H1–H5; gates.
5. **Experimental protocol** — this document, condensed.
6. **Volume and feature baselines** — Figure 2–3, Tables 2–3; H1–H2. Evidence: Exp 0–2.
7. **Temporal and cross-label validity** — Figure 4–5, Table 4; H3–H4. Evidence: Exp 3 if Gate B.
8. **Downstream review allocation** — Figure 6; H5. Evidence: Exp 4. Null allowed.
9. **Discussion** — what the community should stop claiming; what remains open.
10. **Limitations** — no adjudicated fraud; LEIE is enforcement; PUF suppression; power; no humans; no notes.
11. **Reproducibility** — manifests, seeds, commands.
12. **Conclusion** — only claims that passed the ledger.

---

# 19. Engineering roadmap

Do not implement in this phase.

### P0 — Data validity (before any confirmatory model)

| Task | Depends on | Effort | Produces |
|---|---|---|---|
| Raw-file manifest + SHA-256 | Existing `data/raw` | 0.5 day | `data_manifest/` |
| Kaggle ↔ DE-SynPUF column map | CMS codebook | 1–2 days | Provenance appendix |
| Leak-free feature rebuild spec (train-only impute/percentiles; no full graph) | This protocol | 2–3 days | Research code, not production rewrite |
| Official-split loader matching sklearn 80/20 seed 42 | sklearn in research env | 0.5 day | Exp 0 input |
| LEIE type parser + date parser | LEIE CSV | 1 day | Label builder |
| Multi-year PUF download plan (2018, 2020, 2022, plus needed neighbors) | Network; ~0.5–1 GB/year | 1–2 days | Gate B input |

### P1 — Core reliability experiments

| Task | Depends on | Effort | Experiment |
|---|---|---|---|
| B0–B6 on official Kaggle split | P0 split loader | 1–2 days | **Experiment 0** |
| Feature-family ablations + quintile strata | Exp 0 | 2–3 days | Exp 1 |
| Leak-free vs leaky (H2) | Leak-free spec | 2 days | Exp 2 |
| Year-forward LEIE cohorts | Gate B data | 1–2 weeks | Exp 3 |

### P2 — Secondary decision experiments

| Task | Depends on | Effort | Experiment |
|---|---|---|---|
| Budget grid + top-k vs calibrated vs two-threshold | Exp 2/3 scores | 2–4 days | Exp 4 |
| Optional conformal B8 | Exp 4 | 2–3 days | Exp 4b |
| Cost-ratio dominance plot | Exp 4 | 1 day | Figure 6 companion |

### P3 — Manuscript / outreach

Only after Gates are scored. No faculty email before Experiment 0 + a written Gate card.

**Critical path:** P0 split loader → **Experiment 0** → Gate A → (if pass) P0 PUF/LEIE → Gate B → Exp 3 → Gate D memo → outline §§6–8.

---

# 20. Experiment 0 specification

**Name:** Official-split volume baseline vs current full model  
**Purpose:** Maximum information per day; can trigger F1 / Gate A fail and kill the volume headline.  
**This is the only experiment that should be implemented first.**  
**It is not implemented in this phase.**

### Dataset

`data/processed/provider_modeling_table.csv` (5,410 rows). Label = `PotentialFraud` as stored (already 0/1).

### Split

Exact:

```python
train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
```

using the same sklearn version class as the committed run if possible. Report n_train, n_test, n_pos_test. Expected n_test = 1,082 if sklearn rounding matches the historical run.

### Features

- **B1:** `total_reimbursed` only, used as a ranker (no model).
- **B6:** all numeric columns currently used by `src/modeling.py` `_get_model_features` (IDs and `median_claim_date` dropped). **Do not change this set in Experiment 0.** The point is to reproduce the *current* protocol, leaks included.

### Models

- B0: random (analytic AUROC 0.5).
- B1: ranker.
- B2: best single feature by **train** AUROC, then test (report which column).
- B3: balanced logistic regression on F_VOLUME only (train-only scaling).
- B6: `RandomForestClassifier(n_estimators=200, class_weight="balanced", max_depth=12, random_state=42, n_jobs=-1)`.

Do **not** run RandomizedSearchCV. Do **not** use the temporal split. Do **not** touch CMS or Part B.

### Primary metric

Test **AUROC**.

Secondary: test AUPRC; 95% bootstrap CI (1,000, provider units); \(\Delta = A_{B6}-A_{B1}\) with paired bootstrap CI.

### Expected comparison

B6 should be near committed 0.9526 if the environment matches. B1 full-table AUROC is already 0.9375; test-set B1 is **unknown until this run**.

### Success criterion (Gate A pass / H1 supported)

\(A_{B1}/A_{B6} \ge 0.95\) **or** \(A_{B6}-A_{B1} \le 0.030\).

### Failure criterion (F1 / Gate A fail)

\(A_{B6}-A_{B1} > 0.050\) **and** \(A_{B1}/A_{B6} < 0.90\).

### Reproduction check (not a hypothesis)

If B6 test AUROC differs from 0.9526 by **more than 0.010**, stop and diagnose environment / table drift before interpreting H1. A drifted B6 does not silently become the new headline.

### Outputs (when implemented)

`research/results/metrics/exp0.json` containing n, seed, sklearn version, each ladder row’s AUROC/AUPRC, Δ and CIs, and a pointer to the exact feature list.

### What Experiment 0 is not

Not a leak-free paper result. Not a LEIE result. Not a license to write “benchmarks mislead” in the abstract. Only a Gate A measurement.

---

# 21. Prior-art boundary

## Already known

- Supervised Medicare “fraud” models on CMS PUF labeled with LEIE (Bauder & Khoshgoftaar series; Hancock, Bauder, Wang, Khoshgoftaar, *J. Big Data* 2023).
- Systematic reviews of health-insurance claim ML (du Preez et al., *AIIM* 2025).
- Heavy student/academic use of the Kaggle `PotentialFraud` table, including graph models.
- Cost-sensitive learning (Elkan 2001).
- Selective classification / reject option (Geifman & El-Yaniv 2017; surveys 2024).
- Learning to defer (Mozannar & Sontag 2020).
- Cost-sensitive deferral with workload constraints (Alves / Mao et al., arXiv:2403.06906, TMLR).
- Calibration of modern models (Guo et al. 2017) and ECE (Naeini et al. 2015).
- DE-SynPUF is synthetic and was designed for software testing, not outcome research.

## Partially known

- That high-volume Kaggle providers are more often flagged (blogs, EDA notebooks). **Not** standardized as a single-column AUROC vs full model under a frozen split.
- That LEIE is an imperfect proxy (Hancock et al. discuss imbalance and exclusion types; they still title papers “fraud detection”).
- Temporal evaluation in this repo is a median-date cut, not a published standard.

## Apparently under-documented (candidate contribution)

A **single protocol** that jointly reports:

1. a predeclared volume ranker next to the full model on the official Kaggle split,
2. an explicit label-permission matrix (benchmark flag ≠ exclusion ≠ quality),
3. leak-free vs leaky preprocessing,
4. year-forward PUF × **filtered, dated** LEIE,
5. a compact top-k vs fancier allocation comparison whose null is allowed.

Wording: **“We systematically evaluate…”** — not “we are the first…”

## What this paper is not claiming

- A new classifier.
- SOTA AUROC.
- A new deferral algorithm.
- A human–AI user study.
- LLM-based claims understanding.
- Operational C_FN/C_FP for any insurer.

---

# 22. LLM disposition (Phase 14 decision)

**REMOVE COMPLETELY** from the scientific core.

Burden of proof for KEEP was not met:

- No claim notes.
- No real policy corpus.
- LLM output is not a feature and is not scored.
- Committed `review_PRV51560_llm.txt` copies the few-shot example (“fifteen times”, “top-20”) while the same packet states 23.1×.

Optional **one sentence** in Limitations, citing that existing file. No new LLM experiment. Repository branding (“GenAI”) is not a reason to retain it.

---

# 23. Decision / review-budget experiment (compact)

Only after leak-free scores exist.

**Policies:** (1) random review; (2) top-k by raw p̂; (3) probability threshold that yields the same k; (4) threshold on validation-calibrated p̂, same k; (5) optional two-threshold or conformal rule with matched review count.

**Budget grid:** `{0.5%, 1%, 2%, 5%, 10%, 20%}` of **providers** in the test set. Anchored as a **sensitivity range**. The only public operational anchor located is that Medicare medical review covers **<1% of claims** — not a license to call 10–20% “realistic.”

**Cost-ratio grid (sensitivity only):** \(C_{FN}/C_{FP} \in \{1,2,5,10,20,50,100\}\); \(C_H/C_{FP} \in \{0.1,0.5,1,2,5\}\). No single ratio is “the” cost.

**H5 uses precision@k**, not expected cost, as the decider.

If LEIE positives are <200, run this block **only on Kaggle** and label it “benchmark-only; not operational.”

---

# 24. Data-leakage checklist

A run is **invalid** unless every item is true.

- [ ] Label column not in X
- [ ] No feature computed from the label
- [ ] No post-event utilization in X (LEIE: no billing after `EXCLDATE`; no same-year circular join)
- [ ] Temporal order: features through t; label after t
- [ ] One row per provider / NPI-year; duplicates documented
- [ ] Features available at the as-of date
- [ ] Imputer fit on **train** only
- [ ] Scaler / percentile / z-score fit on **train** only
- [ ] Feature selection (B2) on **train** only
- [ ] Calibration fit on **validation** only
- [ ] Hyperparameters (if any after Exp 0) chosen without test
- [ ] Graph features, if used, built from **train-time edges only**; test nodes may connect only to train (or are omitted)
- [ ] No target encoding
- [ ] IDs not used as features
- [ ] Dates not used as features except to define splits
- [ ] Kaggle benchmark rows never mixed into LEIE or CMS NH models
- [ ] Project synthetic claims never mixed into confirmatory tables
- [ ] LEIE primary codes applied before looking at model metrics
- [ ] Previously excluded NPIs dropped from the risk set
- [ ] CMS NH quality scores not described as FWA features
- [ ] No test information in published “CV on full data” numbers (repo current CV is invalid; do not cite it as independent)

---

# 25. Contribution hierarchy (do not reverse)

1. **Measurement** — what the benchmark ranker actually uses (volume).
2. **Label provenance** — L5 vs L2 vs L6; DE-SynPUF/schema status.
3. **Evaluation validity** — random vs leak-free vs year-forward.
4. **Decision consequence** — top-k vs more complex allocation (null allowed).

---

# 26. Cost and budget honesty (frozen limitations)

- There is **no** authoritative public C_FN/C_FP for insurance FWA at provider level.
- False Claims Act multipliers are not per-decision costs.
- Review-budget percentages in this protocol are **sensitivity parameters**, not SIU staffing facts.
- Distinguishing claim-level review rates from provider-level review rates is mandatory in the text.

---

# 27. Independent forensic numbers (not paper results)

Recorded so Experiment 0 has a baseline of what was already recomputed **without** retraining the model suite:

| Quantity | Value | Protocol |
|---|---|---|
| Providers / positives | 5,410 / 506 | Committed table |
| RF test AUROC / AUPRC (committed) | 0.9526 / 0.7343 | sklearn 80/20 seed 42 (historical run) |
| `total_reimbursed` **full-table** AUROC / AUPRC | **0.9375** / 0.6857 | Mann–Whitney on all 5,410; **not** the official test split |
| `total_deductible_amount` full-table AUROC | 0.9158 | Same |
| Reimbursement Q5 flag rate | 39.8% (431/1,082) | Quintiles of `total_reimbursed` |
| Reimbursement Q1 flag rate | 0.18% (2/1,082) | Same |
| CMS flagged | 3,315 / 14,699 = 22.55% | Matches metrics JSON; red-team 3,161 not replicated |
| Part B LTC positives | 25 / 193,290 | Unusable as confirmatory |
| LEIE `1128b4` share | 33,136 / 83,256 | License, not fraud |
| Claim date span | 2008-11-27 → 2009-12-31 | Raw IP/OP |

These numbers may be cited as **pre-experiment forensics**. They may not be substituted for Experiment 0.

---

# 28. Final validation of this protocol

- No production source code was modified.
- No dataset was replaced or overwritten.
- The full model suite was not retrained.
- No confirmatory experiment was run.
- No paper result was fabricated.
- Every main empirical claim is conditional except labeled forensics.
- “Fraud,” “FWA,” and “exclusion” are not conflated.
- The research question is frozen.
- Experiment 0 has numerical success/failure rules.
- A negative Experiment 0 is scientifically meaningful (Gate A fail).

**Protocol status: FROZEN.**
