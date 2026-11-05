# Independent Red-Team Verdict

**Verdict:** PIVOT
**Scientific viability:** 4/10
**Novelty:** 3/10
**Data validity:** 2/10
**Methodological depth:** 4/10
**Stevens fit:** 7/10
**Current repo reuse:** 40%
**Best research framing:** A reliability-audit / benchmark-criticism (measurement) paper: "public FWA benchmarks reward volume, not fraud" — with the calibration/selective-prediction/cost analysis demoted to one experiment block, not the title.
**Fatal issue, if any:** The headline 0.95 AUC is a provider-revenue ranker on CMS DE-SynPUF *synthetic* claims whose "PotentialFraud" labels are undocumented, volume-correlated, and almost certainly constructed from the same volume features the model consumes; the proposed "calibration + selective prediction + review budget + asymmetric cost" combination is already an established literature (cost-sensitive learning-to-defer with workload constraints; cost-sensitive conformal abstention), so the proposed flagship is neither a fraud detector nor a methodological contribution.

---

# 0. Executive Summary

This is an adversarial review of `docs/PHD_PAPERABILITY_AUDIT.md` ("the Grok audit", 1,196 lines) and of the repository it audited. I independently re-read the code, recomputed the committed statistics, re-derived the label-construction logic, and searched the literature and faculty records. Every empirical claim I could test against committed artifacts **verified** — the Grok audit is unusually accurate about the repo. But its *conclusions* do not survive scrutiny, for three reasons it missed or underweighted:

1. **The Kaggle "real data" is itself synthetic.** The raw CSV headers (`Train_Inpatientdata-*.csv`, `Train_Outpatientdata-*.csv`, `Train_Beneficiarydata-*.csv`) match the CMS 2008–2010 **DE-SynPUF** (Data Entrepreneurs' Synthetic Public Use File) schema field-for-field: `BeneID`, `ClaimID`, `InscClaimAmtReimbursed`, `DeductibleAmtPaid`, `ClmDiagnosisCode_1..10`, `ClmProcedureCode_1..6`, `ClmAdmitDiagnosisCode`, `DiagnosisGroupCode`, `RenalDiseaseIndicator`, `NoOfMonths_PartACov/PartBCov`, the exact 11 `ChronicCond_*` columns, `IPAnnualReimbursementAmt`/`IPAnnualDeductibleAmt`/`OPAnnual*`, Race codes 1=White/2=Black/5=Hispanic, and a 2008-12 → 2009-12 window. This is CMS-generated synthetic Medicare claims data re-shared on Kaggle with anonymized `PRVxxxxx` provider IDs **and an added "PotentialFraud" label whose construction is undocumented**. The Grok audit calls it "a public educational extract of Medicare-style claims" — that understates the problem. The values are synthetic, and the labels are almost certainly a volume/reimbursement heuristic applied to those synthetic values.
2. **The volume-confound is even worse than the audit's (correct) numbers suggest.** My independent recomputation confirms every correlation the audit reported (r(total_reimbursed, fraud) = 0.576; quintile fraud rates 0.8% → 3.1% → 5.2% → 10.0% → 27.6%). But the audit never computed the volume-only *baseline AUC*. I did: **a single feature, `total_reimbursed`, scores ROC-AUC 0.9375 as a ranker; the full Random Forest scores 0.9526.** The entire model contributes ≈ **0.015 AUC** over one column. The "fraud detector" is a provider-revenue ranker.
3. **The proposed novelty cell is occupied.** The Grok audit asserts "what is not crowded: probability quality for SIU queueing; selective prediction with coverage–risk curves on LEIE-labeled Medicare; cost-sensitive three-action policies." Independent search finds direct 2024–2026 prior art: Mao, Mozannar et al., *Cost-Sensitive Learning to Defer to Multiple Experts with Workload Constraints* (arXiv:2403.06906); *Cost-Sensitive Conformal Prediction and Human-in-the-Loop Abstention for Imbalanced High-Stakes Decisions* (arXiv:2607.27143); *Consistency of Selection Strategies for Fraud Detection* (arXiv:2509.18739); *A Framework for Optimizing Human-Machine Interaction in Classification Systems* (arXiv:2601.05974). The combination "calibration + abstention + budget + asymmetric cost" is the standard cost-sensitive deferral literature, and it is already applied to fraud selection.

**Consequence.** The audit's Paper 1 ("When Should a Provider-Risk Model Abstain?") as the flagship is not defensible: the dataset cannot support a fraud-detection claim, and the method cannot support a novelty claim. Its Paper 2 (the reliability audit) is the strongest honest paper in the repo — and the DE-SynPUF discovery *strengthens* it. Final decision: **PIVOT** — keep the repo as the evidence-gathering instrument, demote the selective-prediction/cost analysis to one experiment block, and write the measurement paper.

---

# PART 1 — Claim-by-Claim Verification of the Grok Audit

Method: every claim below was re-checked against committed code, committed CSVs/JSONs, or git history, and recomputed where feasible. Classifications: VERIFIED BY REPOSITORY EVIDENCE / PLAUSIBLE BUT UNVERIFIED / OVERSTATED / INCORRECT / CANNOT BE DETERMINED.

| # | Grok audit claim | Verdict | Evidence (this red team) |
|---|---|---|---|
| 1 | RF ROC-AUC 0.9526 on Kaggle (random split) | **VERIFIED** | `outputs/reports/model_metrics.json`: RandomForest roc_auc 0.9526, pr_auc 0.7343. Caution: `executive_summary.md` and `resume_bullets.md` say 0.9535 — artifacts were regenerated across runs and the numbers drift; any paper must cite one frozen run. |
| 2 | Source of the AUC | **VERIFIED** | 80/20 stratified random split, seed 42, on `data/processed/provider_modeling_table.csv` (`src/modeling.py` `prepare_features` → `train_test_split`). |
| 3 | Train/test methodology | **VERIFIED, with an additional flaw the audit underplayed** | `src/modeling.py:539-541` concatenates train+test and runs "5-fold CV on full dataset" *after* test evaluation — the committed CV numbers are therefore also contaminated, not just redundant. Additionally `prepare_features`/ `prepare_features_temporal` impute missing values with the **full-table** median (`df[feature_cols].median()`) before splitting — an imputation-statistics leak the audit did not flag. |
| 4 | Label construction (Kaggle) | **VERIFIED** | `PotentialFraud` taken verbatim from Kaggle label file (`src/data_ingestion.py` `load_provider_labels`). Provenance is undocumented in the repo and in the Kaggle card. |
| 5 | Provider-volume confounding | **VERIFIED (independently recomputed)** | My JS recomputation on the committed 5,410-row table: r(total_reimbursed)=0.5756, r(inpatient_claim_count)=0.5254, r(unique_beneficiaries)=0.3990, r(total_claims)=0.3742, r(provider_pagerank)=0.3606; quintile fraud rates 0.8/3.1/5.2/10.0/27.6%. Matches the audit's table. |
| 6 | Feature leakage (graph, percentiles) | **VERIFIED** | `src/graph_features.py` builds PageRank/clustering on ALL Train claims then merges into the table *before* splitting (transductive leakage). `src/provider_feature_engineering.py` `_risk_outlier_features` computes `provider_volume_percentile` and `reimbursement_outlier_score` on the full provider table. |
| 7 | Temporal split is confounded | **VERIFIED** | Median-claim-date quantile split over a 366-day window (`prepare_features_temporal`). Recomputations: train n=4,342, mean total_claims 122.9, fraud 10.9%; test n=1,068, mean 23.1, fraud 2.9%; `psi_drift_report.csv` shows PSI(total_claims)=1.25. Right-truncation, not concept drift. |
| 8 | CMS Nursing Home pipeline leakage/circularity | **VERIFIED** | `src/cms_ltc_pipeline.py` `build_label` = Abuse Icon ∨ SFF ∨ Fines≥5 ∨ Denials≥1; features include the very quality/enforcement variables that generate those flags. My recomputation on `cms_ltc_modeling_table.csv`: r(total_weighted_health, flag)=0.49, r(rating_health)=−0.45, r(cycle1_health_score)=0.45; flagged mean rating 1.87 vs 3.14 unflagged. **New finding the audit missed:** `cms_ltc_metrics.json` claims `_label_rate: 0.2255` (n=3,315) but the committed modeling table contains only 3,161 flags (21.5%) — the metrics file and the data file were produced from different snapshots and are inconsistent. |
| 9 | LEIE usage | **VERIFIED** | `oig_leie_summary.csv`: 83,256 records, 8,429 unique NPIs, 1977–2026. `medicare_partb_pipeline.py` `load_leie_npis` uses **all** LEIE NPIs regardless of exclusion type — no Bauder-type fraud-only filter, no exclusion-window rule. |
| 10 | Part B ⋈ LEIE numbers | **VERIFIED** | `medicare_partb_metrics.json`: LTC n=193,290, 25 positives (0.0129%), best RF PR-AUC 0.0007, F1 0.0. **New finding:** README line 140 claims "PR-AUC ≈ 0.018 (GB best)" for this same 25-positive run — 25× the committed GB value (0.0004) and 25× the committed best (0.0007). The README number is not backed by any committed artifact. |
| 11 | LLM role is cosmetic | **VERIFIED** | `src/llm_review.py`: the LLM writes a 2-sentence summary only; the score comes from sklearn; LLM output never re-enters the model. |
| 12 | Few-shot exemplar copying | **VERIFIED (smoking gun)** | `outputs/sample_reviews/review_PRV51560_llm.txt`: generated summary says "more than fifteen times the peer median … pull the top-20 highest-reimbursement claims" while the same packet's structured indicator says **23.1×** ($8,219 vs $356). The prompt's Example 1 contains the exact phrases "fifteen times", "top-20", "clinical documentation review". This is verbatim few-shot regurgitation of numbers that do not describe the case. |
| 13 | Synthetic data / synthetic policy | **VERIFIED** | `data/documents/policy_rules.txt` is a generated compliance-lookalike; `src/synthetic_data_generation.py` is leakage-aware and explicitly targets AUC 0.82–0.92; 50 generated `claim_*.txt` files are boilerplate. `data/README.md` itself states the Kaggle set is "a public educational resource". |
| 14 | Calibration instrumentation exists, no ECE/recalibration | **VERIFIED** | Brier, log-loss, 10-bin quantile reliability diagram in `src/modeling.py`; no ECE, no Platt/isotonic, no calibration slope/intercept; CV on full data after test. |
| 15 | "Real public schema; label provenance weak" for Kaggle | **OVERSTATED (too generous)** | The schema is real but the **values are CMS synthetic (DE-SynPUF)**; see Part 2. The audit's phrasing implies real Medicare-style claims with only the labels being weak. In fact both values and labels are artificial. |
| 16 | "Not crowded: selective prediction + cost for FWA queueing" | **OVERSTATED** | Cost-sensitive deferral with workload constraints and cost-sensitive conformal HITL abstention already exist as methods and are applied to fraud/stakes settings (Part 6). The uncrowded cell is the *specific measurement on public FWA tables*, which is Paper 2, not Paper 1. |
| 17 | Estimated 35% reuse | **PLAUSIBLE BUT UNVERIFIED** | Subjective. For the proposed flagship, 30–40% is fair. For the audit pivot (Paper 2), reuse is higher — feature pipeline, CMS pipeline, LEIE pipeline, PSI, calibration plots, threshold sweep all carry over — I estimate **40–45%**. |
| 18 | Stevens faculty claims | **VERIFIED (with one caveat)** | Yue Ning, Denghui Zhang, Violet Chen, Onur Asan verified at Stevens with matching research profiles (Part 17); Feng Mai verified as moved (University of Iowa). Caveat: Denghui Zhang's fit collapses if the LLM component is removed (audit itself concedes 6/10 in that case). |
| 19 | Git history = portfolio polish | **VERIFIED** | `git log`: 15 commits `ce71d04`→`c96da72`, all portfolio/presentation-oriented ("recruiter and interview readiness", "Final scope freeze", dashboard/Docker polish). |
| 20 | Bauder–Hancock protocol is the publication-standard public Medicare fraud table | **VERIFIED** | Hancock et al. 2023 (*Journal of Big Data* 10:154) and the Bauder–Khoshgoftaar series confirm CMS PUF + LEIE with exclusion-type filtering as the standard; the repo's Part B join implements none of the protocol's filters. |

**Verdict on the audit as a document:** the audit is a *reliable description of the repository* and an unreliable *strategist*. Every numeric claim about the repo checks out; its two strategic claims — (a) "the open cell is calibration + abstention + cost for FWA" and (b) "the Kaggle table is a usable public benchmark if treated honestly" — are wrong or badly overstated in light of the DE-SynPUF provenance and the 2024–2026 prior art.

---

# PART 2 — Attack the Dataset

## A. The Kaggle dataset: provenance and structure

**What it actually is.** Field-by-field, the raw CSVs are the CMS 2008–2010 **DE-SynPUF** (synthetic) schema:

- Beneficiary file: `BeneID, DOB, DOD, Gender, Race, RenalDiseaseIndicator, State, County, NoOfMonths_PartACov, NoOfMonths_PartBCov, ChronicCond_Alzheimer|Heartfailure|KidneyDisease|Cancer|ObstrPulmonary|Depression|Diabetes|IschemicHeart|Osteoporasis|rheumatoidarthritis|stroke, IPAnnualReimbursementAmt, IPAnnualDeductibleAmt, OPAnnualReimbursementAmt, OPAnnualDeductibleAmt` — the exact DE-SynPUF beneficiary layout, including the distinctive 11 chronic-condition flags.
- Claims files: `ClaimStartDt/ClaimEndDt, InscClaimAmtReimbursed, DeductibleAmtPaid, ClmAdmitDiagnosisCode, DiagnosisGroupCode, ClmDiagnosisCode_1..10, ClmProcedureCode_1..6` — the DE-SynPUF claims layout.
- The `fairness_audit.py` RACE_LABELS mapping (1=White, 2=Black, 5=Hispanic) is the DE-SynPUF race coding.
- 138,556 beneficiaries, 40,474 inpatient + 517,737 outpatient claims, dates 2008-12 → 2009-12 (366 days) — consistent with a DE-SynPUF sample window.

DE-SynPUF is **synthetic data generated by CMS from a 5% sample of real claims**. The Kaggle uploader anonymized provider IDs (`PRVxxxxx`) and appended a `PotentialFraud` Yes/No column (506/5,410 = 9.35%). Nothing in the Kaggle card, the repo, or any public documentation I can find explains how those 506 labels were assigned.

**Answering the Part-2 questions:**

- **Provenance:** CMS DE-SynPUF re-share + added labels. CC0 license, but the underlying values are synthetic.
- **Original source:** CMS synthetic claims (RTI-generated), not adjudicated insurer data.
- **Are labels genuine?** No evidence they are. They are not SIU outcomes, not DOJ/OIG actions, not settlements. Given the monotone quintile gradient (0.8% → 27.6% fraud rate across claim-count quintiles) and the 0.58 correlation with reimbursement, the most parsimonious hypothesis is that the uploader *constructed* the labels with a volume/reimbursement rule on the same tables the model trains on.
- **Are labels constructed?** **Almost certainly, and almost certainly from the model's own features.** This is the worst possible failure mode: not just weak labels, but labels derived from the predictors. If true, "fraud detection" AUC on this set measures agreement between two volume-based statistics, and the achievable AUC is bounded below by the label rule's consistency, not by any fraud signal.
- **Size:** 5,410 providers × 35 committed columns (27 engineered + 5 graph + 3 risk/outlier features + label + dates).
- **Feature definitions:** provider-level aggregations of volume, reimbursement, physician counts, patient demographics, durations, code diversity (Part 1 evidence).
- **Granularity:** provider-level (labels are per-provider; claims exist but no claim-level labels).
- **Temporal coverage:** one 366-day window; no multi-year structure.
- **Duplicates:** 0 duplicate Provider, 0 duplicate CCN (verified).
- **Class balance:** 9.35% — an order of magnitude above operational FWA prevalence (<1–2% in most SIU/LEIE studies), which mechanically inflates ROC-AUC and calibration capacity.
- **Synthetic/transformed:** synthetic values (DE-SynPUF) + engineered aggregations + full-table percentiles/z-scores.
- **Does provider volume strongly predict the target?** Yes — decisively. See below.

## B. The volume hypothesis — tested directly

I computed rank-based AUCs of pure volume features against `PotentialFraud` on the committed table (no model, no split — a ranking baseline):

| Baseline ranker | ROC-AUC |
|---|---|
| `total_reimbursed` (single column) | **0.9375** |
| log(claims)+log(reimbursement) (2 columns, no learning) | **0.9062** |
| `inpatient_claim_count` | 0.8682 |
| `unique_beneficiaries` | 0.8217 |
| `total_claims` | 0.8098 |
| `provider_pagerank` (leaky graph feature) | 0.8025 |
| Committed Random Forest (32 features) | 0.9526 |

**A trivial volume-only ranker recovers 98.4% of the headline AUC.** The entire model, graph features, clinical-mix features, and tuning contribute ≈ **0.015 AUC**. The Grok audit's H1 ("volume-only baseline closes most of the gap") is not just plausible — it is already true at the level of a single column, before any model is fit.

**How damaging is this?** For Direction A (insurance fraud prediction): fatal. A paper whose best model is 1.6% AUC above a one-column revenue ranker has no detection claim. For Direction B (decision policies): the benchmark is usable *only* as a toy with a known label-construction bias — any selective-prediction result on it will transfer to nothing, and reviewers who know the dataset (many do) will ask why the authors studied a volume heuristic. The audit's "marginally usable as one public benchmark inside a reliability paper" is the correct ceiling, and even that ceiling requires the paper to say "the labels appear to be constructed from volume" — which then makes the benchmark's *predictive* arm pointless and leaves only its *measurement* arm (how much of published-style AUC is volume) alive.

## C. Volume-proxy variable inventory (all present in the committed table)

Direct volume: `total_claims`, `inpatient_claim_count`, `outpatient_claim_count`. Provider size: `unique_beneficiaries`, `unique_attending/operating/other_physicians`. Reimbursement volume: `total_reimbursed`, `total_inpatient_reimbursed`, `total_outpatient_reimbursed`, `total_deductible_amount`. Aggregate utilization: `claim_frequency_per_beneficiary`, `reimbursement_per_beneficiary`, `provider_volume_percentile`, `provider_pagerank`, `avg_co_provider_count`, `diagnosis_code_diversity` (grows with volume), `max_admission_duration` (r=0.52 — long-stay inpatient volume). That is ~16 of the 32 model inputs. With `class_weight=balanced` and a 9.35% base rate, the RF's ranking is dominated by these.

## D. The other two datasets, briefly re-attacked

- **CMS Nursing Home:** real data, but the label is an OR of inspection/enforcement outcomes and the features are the inspection variables that produce those outcomes (r≈0.45–0.50). Predicting "CMS already flags this home" from CMS's own quality scores is circular, not impressive. Usable only as a named proxy-label robustness set. **Also inconsistent**: metrics JSON (label rate 22.55%) vs committed table (21.5%).
- **Medicare Part B 2023 ⋈ LEIE:** the only real exclusion label, but n⁺=25 in the LTC cut (0.0129%), PR-AUC 0.0007, F1 0.0 — statistically empty. Survivorship: an excluded provider generally cannot bill, so the 25 "positives" are a peculiar residual (still-billing or recently-billing excluded NPIs). Temporal inversion: 2023 utilization "predicting" an exclusion that may have been imposed for earlier conduct (Part 4). The README's "PR-AUC ≈ 0.018" is unsupported by committed artifacts.

**Part-2 verdict: no current dataset supports a fraud-detection or decision-policy paper as stated.** Only a *measurement* paper survives, and it survives precisely because the data are this broken.

---

# PART 3 — Target-Leakage Audit

## Intended chronology

`t0 → features observable at decision time` (claims history, billing, demographics as-of date D)
`t1 → model decision` (score, auto-clear / review / investigate)
`t2 → investigation / exclusion / enforcement`
`t3 → outcome` (adjudicated fraud or exclusion)

## Feature classification for the Kaggle path (committed table)

| Feature | Class | Reason |
|---|---|---|
| Raw volume/$/demographic aggregations | **Safe** (as-of t0) | Observable at decision time; but see the label-construction caveat: if `PotentialFraud` was itself built from these columns, "safe feature leakage" is irrelevant — the task is circular by construction. |
| `provider_volume_percentile` | **Leaky** | Rank percentile computed over the **entire** provider population including test/future providers (`_risk_outlier_features`, full table). A real deployment would know the historical population, not the future one. |
| `reimbursement_outlier_score` | **Leaky** | Global median/std of `avg_reimbursed_per_claim` computed on the full table before splitting. |
| `provider_pagerank`, `provider_clustering_coefficient`, sharing rates | **Leaky (transductive)** | `graph_features.py` builds the graph on ALL Train claims and merges before splitting; a test provider's PageRank uses edges to other test providers and to train providers that a true train-time computation would not see. |
| Missing-value imputation | **Leaky (statistical)** | Train and test both imputed with the **full-table** median (`prepare_features`, `prepare_features_temporal`) — test-set distribution statistics bleed into train-time preprocessing. |
| 5-fold "CV" | **Leaky (evaluation)** | CV run on concatenated train+test after test evaluation (`modeling.py:539-541`); CV numbers are not an independent stability estimate. |
| `rule_based_risk_score` | Excluded correctly | `EXCLUDE_FROM_MODEL` — the one leakage control the repo implements properly. |
| `median_claim_date` | Used only for splitting | Correctly dropped from features. |

## CMS path — circular by construction

Label: `Abuse Icon ∨ SFF/SFF-Candidate ∨ Fines≥5 ∨ Denials≥1`. Features: `rating_health`, `rating_overall`, `cycle1_deficiencies`, `cycle1_health_score`, `total_weighted_health`, `infection_citations`, staffing/turnover. SFF designation, fines, and payment denials are *produced by* the same health-inspection deficiency scores that appear as features. The t0/t2 separation collapses: features and label are contemporaneous outputs of one inspection process. The audit's r(flag, health-score)≈0.5 and flagged-vs-unflagged rating gap (1.87 vs 3.14) confirm the circularity. **This is not an FWA model; it is a re-derivation of CMS's own flag.**

## Part B path — temporal inversion

`excluded_for_fraud = NPI ∈ LEIE` (any exclusion, any date, any type). Features are **CY2023** billing. But an exclusion in LEIE may have begun in 2005 or 2024; the 2023 billing of an excluded provider is either impossible (already excluded → cannot bill) or post-dates the misconduct. The model cannot distinguish "excluded long ago, still in a gray zone" from "about to be excluded". Predicting the past with the present violates `X_t → Y_(t+k)`.

## Verdict

The implementation violates the chronology in all three paths. The only leakage-free science obtainable from the current artifacts is *describing* these violations (the audit paper), not training on top of them.

---

# PART 4 — CMS / LEIE Ground-Truth Challenge

LEIE is the HHS-OIG **List of Excluded Individuals/Entities** — the *current* list of persons/entities barred from federal healthcare programs under 42 U.S.C. §1128 (mandatory and permissive exclusions), updated monthly.

**1. What qualifies someone for LEIE?** Mandatory exclusions: convictions for Medicare/Medicaid program-related crimes (§1128(a)(1)); patient abuse/neglect convictions (a)(2); felony healthcare-fraud convictions (a)(3); felony controlled-substance convictions (a)(4). Permissive exclusions (the bulk of the list): license revocation/suspension/surrender (§1128(b)(4)) — the repo's own taxonomy says ~40% of LEIE entries; misdemeanor fraud convictions (b)(1); fraud/theft/embezzlement (b)(2); controlled substances (b)(3); exclusions by other agencies (b)(5); excessive charges/unnecessary services (b)(6); fraud and kickbacks (b)(7); non-program fraud convictions (b)(8); **defaults on health-education loans** (b)(14); and quality-of-care referrals under §1156.

**2. Is LEIE equivalent to fraud?** **No.** It contains license revocations, loan defaults, and agency-to-agency exclusions that are not fraud, and it contains *fraud-conviction* exclusions that are a narrow, enforcement-visible subset of fraud.

**3. Equivalent to insurance FWA?** **No.** FWA is a payer-operational continuum (fraud / waste / abuse / error). LEIE captures a federal enforcement endpoint of a subset of F. Waste and abuse never appear in LEIE.

**4. Are exclusions caused by many other reasons?** Yes — the (b)(4) license-revocation channel alone is ~40%, and (b)(14) loan defaults are on the list.

**5. Are fraud cases missing from LEIE?** **Yes, structurally.** Cases that are never convicted (civil settlements, False Claims Act resolutions without exclusion, ongoing investigations), cases resolved by prepayment edits or payment suspension without exclusion, cases where the provider went out of business, and fraud committed by entities that are excluded under a different name. Also, exclusions are **reinstatable** — a provider reinstated drops off the current list, so "not on today's LEIE" ≠ "never excluded".

**6. Lag between misconduct and exclusion?** **Substantial and variable.** Exclusion follows conviction or agency action; investigations and prosecutions run years. An exclusion dated 2023 can reflect conduct from 2018. The repo's own snapshot spans 1977–2026, and the pipeline ignores exclusion dates entirely.

**7. Provider-level or claim-level?** **Provider/entity-level.** LEIE says nothing about which claims were fraudulent.

**8. Can historical features be aligned to future exclusions?** Partially, using `EXCLDATE` as a windowing anchor: features from year t, label = exclusion with `EXCLDATE ∈ (t, t+k]`. But: (i) only a few hundred Part B NPIs per year are excludable and billable pre-exclusion (the 2023 cross-section had 207 in the full universe, 25 in LTC); (ii) the current-list snapshot loses reinstated exclusions (retroactive label attrition); (iii) exclusion follows the *detected, prosecuted* portion of misconduct — the label is enforcement activity, not fraud incidence.

**9. Is predicting future exclusion scientifically different from detecting fraud?** **Yes.** It is **enforcement-risk prediction**: a joint function of misconduct *and* the enforcement system's capacity to detect/prosecute it. A provider with identical billing behavior may be excluded in one district and never charged in another. The literature (Bauder/Hancock) treats LEIE as the best available public *proxy* and filters by fraud-type exclusion codes; it does not claim fraud detection.

**10. Could this become a proxy task rather than the claimed task?** It already is. Any paper that writes "we detect fraud" while training on LEIE labels is claiming the proxy task under a stronger name. A defensible paper writes "we predict provider exclusion / enforcement risk — a proxy for the fraud the enforcement system catches."

**Verdict:** LEIE is **NOT defensible as fraud ground truth**. It is defensible **ONLY AS A PROXY** for serious, enforcement-visible misconduct — and then only with (a) fraud-type exclusion filtering (Bauder protocol), (b) `EXCLDATE` windowing, (c) pre-exclusion utilization only, and (d) labels named "exclusion", never "fraud". The repo's current usage (any-exclusion, any-date, current-year billing) satisfies none of these.

---

# PART 5 — Temporal Validity

**Can the proposed Train 2021–2023 / Val 2024 / Test 2025 design be built?** With CMS Part B PUF: **yes in principle** — PUF files exist per calendar year (2013→present, multi-year downloads available). With the Kaggle table: **no** — it is a single 366-day synthetic window whose labels appear to be constructed from within-window volume; there is no past/future structure, and any "temporal" split merely re-sorts providers by their median claim date inside the same window.

**What the current "temporal" evaluation actually measures.** Providers are split by the 80th percentile of per-provider median claim date. Providers active late in the window have truncated histories: train mean 122.9 claims vs test 23.1; fraud 10.9% vs 2.9%; PSI(total_claims) = 1.25. The "temporal drop" (AUC 0.95 → 0.88–0.89) is mostly **right-truncation of late-entering providers**, not distribution shift. If the labels were constructed from volume, part of the drop is also the label rule degrading on truncated volumes. This is a tutorial example of the failure mode, not a shift experiment.

**Correct temporal design for a rebuilt (pivoted) paper:**

- **Observation window:** calendar year t (and optionally t−1, t−2) of Part B utilization, features reconstructed **as-of December 31 of year t** — no full-cohort percentiles, no future-edge graph structure, no retroactive LEIE reinstatements.
- **Prediction window:** exclusion events with `EXCLDATE ∈ (t+1, t+2]` (and a sensitivity variant (t+1, t+3]).
- **Label filters:** fraud-type exclusion codes only (1128(a)(1), (a)(3), (b)(1), (b)(7), 1128A as the standard subset); providers with exclusions before t are removed from the risk set (they cannot bill — survivorship).
- **Cohorts:** rolling year pairs (2018→2019, …, 2023→2024) or grouped Train 2018–2021 / Val 2022 / Test 2023→2024 — not the audit's 2021–2023/2024/2025 numbers, which are arbitrary until the data are checked for positive counts per year.
- **Known limitation:** this yields a few hundred positives across all years; every ECE bin, subgroup, and bootstrap claim must be power-checked against that (Part 12).

**The constraint that will dominate everything:** with ~25–207 positives per year at 0.01–0.02% prevalence, the "calibrated selective prediction with review budgets" experiment the Grok audit proposes **cannot be run with meaningful statistics on real exclusion labels** in the multi-year design either — it will be a ranking/RR (risk ratio) exercise, not a coverage–risk-curve exercise. This is the single strongest argument for the measurement pivot.

---

# PART 6 — Novelty Attack (independent literature review, 2018–2026)

**Cluster-by-cluster verdict on "has this been done":**

| Research cluster | Status | Representative work |
|---|---|---|
| Insurance/healthcare/Medicare fraud ML | **Saturated** | Bauder & Khoshgoftaar (2018–2024 series); Hancock, Bauder, Wang, Khoshgoftaar, *J Big Data* 10:154 (2023); Johnson & Khoshgoftaar (2019); du Preez et al., *AIIM* (2025) systematic review; Mayaki & Riveill (2022); Yoo et al. GraphSAGE on this exact Kaggle set |
| Cost-sensitive fraud classification | **Standard since 2001** | Elkan, *IJCAI* (2001); the entire cost-sensitive learning literature |
| Selective prediction / reject option | **Established** | Geifman & El-Yaniv, *NeurIPS* (2017); Hendrickx et al. reject-option survey (2024); Lee et al. Fair Selective Classification (*ICML* 2021); Choi et al. conservative prediction (TMLR 2024) |
| Learning to defer / human-AI delegation | **Established** | Mozannar & Sontag, *ICML* (2020); Mao, Mozannar et al. (AISTATS 2024) score-based abstention |
| **Cost-sensitive deferral + workload/budget constraints** | **Established — direct collision** | **Mao, Mozannar, Liang, et al., "Cost-Sensitive Learning to Defer to Multiple Experts with Workload Constraints" (arXiv:2403.06906, 2024)** |
| Conformal risk control / abstention with guarantees | **Established** | Angelopoulos & Bates (2021/2023); cross-conformal anomaly detection (ICML 2025); robust conformal outlier detection (ICML 2025) |
| **Cost-sensitive conformal + human-in-the-loop abstention** | **Occupied as of 2026 — direct collision** | **"Cost-Sensitive Conformal Prediction and Human-in-the-Loop Abstention for Imbalanced High-Stakes Decisions" (arXiv:2607.27143)** |
| **Selection strategies specifically for fraud** | **Occupied** | **"Consistency of Selection Strategies for Fraud Detection" (arXiv:2509.18739)** |
| **Optimizing human-machine interaction in classification under constraints** | **Occupied** | **"A Framework for Optimizing Human-Machine Interaction in Classification Systems" (arXiv:2601.05974)** |
| Calibration | **Established** | Guo et al. *ICML* (2017); Silva Filho et al. calibration survey; Naeini et al. (2015); beta/Platt/isotonic tooling |
| Calibration under shift / recalibration | **Established** | Ovadia et al. *NeurIPS* (2019); online probability recalibration under shift (recent); longitudinal clinical model-shift evaluations (Stanford/Shah line) |
| Review-budget / triage allocation | **Established as constrained ranking** | queueing/triage literature; the deferral-with-workload line above |
| Resource-constrained fraud investigation | **Thin but non-empty** | selection-strategies-for-fraud line above; SIU-industry work not public |

**Direct answer to the attack question.** The specific combination "calibration + selective prediction + review budget + asymmetric cost" is **already standard literature**, in some cases in a strictly stronger form than the proposal: Mao et al. (2024) solves cost-sensitive deferral under explicit **workload constraints** with theoretical guarantees; the 2026 conformal-abstention paper does cost-sensitive risk control with human-in-the-loop abstention for imbalanced high-stakes settings; and there is a 2025 paper on selection strategies *for fraud* specifically. The Grok audit's "open cell" claim is false for the method and only marginally true for the application (insurance FWA + public tables).

**Application novelty vs methodological novelty.** What remains unclaimed: a *measurement* showing that published-style FWA AUCs collapse under (i) a volume baseline, (ii) leak-free temporal splits, and (iii) label-ontology separation — and documenting that the field's favorite Kaggle benchmark is CMS synthetic data with volume-derived labels. That is application-level *evidence*, not methodological novelty. It is real, it is publishable in applied/reproducibility venues, and it is Paper 2 — not Paper 1.

---

# PART 7 — The "So What?" Test

| Claim | Classification | Reasoning |
|---|---|---|
| A. Calibration improves insurance-fraud decision making | **Established in general; would be a small empirical note here** | Decision theory long ago showed expected-cost-optimal rules use calibrated probabilities. Showing it again on one synthetic benchmark adds little. The only open empirical question is *magnitude under label-constructed data* — which is part of the audit, not a standalone claim. |
| B. Abstention improves safety | **Already established** | Selective-prediction literature (coverage–risk curves, Geifman/El-Yaniv 2017; conformal risk control). A fraud-flavored re-derivation is not a contribution. |
| C. Review-budget optimization improves operations | **Reduces to ranking under a capacity constraint** | With a fixed budget and expected-cost objective, the optimal review set is top-k by expected cost reduction. "Optimization" is a re-branding of the same ranking the models already do. The paper would need to show the *automation side* (auto-clear/auto-investigate bands) changes outcomes materially — Part 10 argues that is unlikely to beat top-k. |
| D. Cost-sensitive escalation is useful | **Standard decision theory** | Elkan (2001) is 25 years old; cost-sensitive deferral with workload constraints (Mao 2024) already formalizes the exact setting. |
| E. Temporal CMS validation makes the paper novel | **Better evaluation practice, not a contribution** | Correct temporal protocols are baseline hygiene in 2026, and temporal-shift/calibration literature is mature. It strengthens a paper; it cannot be the paper. |

**Verdict:** none of A–E survives as a headline contribution. Their sum — executed as a standardized audit protocol across the three public tables — *is* a defensible measurement contribution. The "so what" answer is therefore: "because the community's favorite public fraud benchmark is a volume label on synthetic claims, and no one has documented that cleanly."

---

# PART 8 — Cost-Model Attack

The proposal assumes an asymmetric cost `C_FN > C_FP` (the audit sketches ratios like 5/20/50). **There is no authoritative public source for C_FN/C_FP in insurance FWA.** What exists:

- False Claims Act multipliers (treble damages + per-claim penalties) — penalties for *proven* fraud, not per-decision FP/FN costs.
- OIG/CMS program-integrity recoveries and CMP amounts — aggregates, not marginal decision costs.
- Insurer SIU operational economics (investigation cost per case, average fraud recovery per case) — proprietary; occasionally in industry publications as ranges, not usable as a "true" ratio.
- Investigation costs: a Medicaid fraud investigation can cost thousands to tens of thousands per case; a claim-level overpayment may be hundreds to thousands. A *claim-level* FN (missed $500 overpayment) plausibly costs ~C_FP; a *provider-level* FN (missed multi-year scheme) plausibly costs 10–100×. The correct ratio depends on the decision unit, which the proposal never fixes.

**"Why 10?" has no answer — so do not ask it.** Any single ratio is indefensible. The rebuilt paper must:

1. Present the policy as a function of the cost vector, not a single operating point.
2. Sweep `C_FN/C_FP ∈ {1, 2, 5, 10, 20, 50, 100}` and human-review cost `C_H ∈ {0.1, 0.5, 1, 2, 5} × C_FP`.
3. Report the *region* of cost space where the selective policy beats each baseline — a dominance plot, not one bar chart.
4. Pre-register the primary comparison at a neutral middle ratio (e.g., 10× and 50×, reported as sensitivity points, not "the" costs).
5. Include an explicit "cost ratio cannot be grounded" limitation paragraph. Any reviewer will demand it; better to volunteer it.

**Robustness requirement:** the main conclusion must be a statement like "for all C_FN/C_FP ∈ [2, 100], policy X is within ε of the best baseline" — not "policy X wins at 10×".

---

# PART 9 — Review-Budget Attack

**Grounding.** There is one solid public anchor: **Medicare reviews less than 1% of claims** (AAPC / Home Health & Hospice Week, industry reporting on CMS medical review; the RAC/CERT/TPE/UPIC programs all sample rather than review). CMS's own program-integrity machinery reviews a tiny fraction of the ~1 billion annual claims. Private SIU review rates are proprietary and vary by line of business, but the same order of magnitude (≪1% of claims; higher at provider level) is the honest prior.

**Therefore:** any budget b ∈ {1%, 2%, 5%, 10%, 20%} of providers is **not operationally realistic as a claim-level review rate** and only the low end is defensible even at provider level. The paper should:

- Frame budgets as a **sensitivity parameter** over {0.5%, 1%, 2%, 5%, 10%, 20%}, explicitly anchored to "Medicare reviews <1% of claims" as the only public data point.
- Distinguish *claim-level* budgets from *provider-level* budgets (reviewing 1% of providers ≠ reviewing 1% of claims — the provider-level experiments operate on 5,410 providers, where even 20% = 1,082 providers is a tiny SIU unit's quarterly load).
- Never write "operationally realistic budget of 10%" as a fact.

---

# PART 10 — Selective-Prediction Attack

**The seven baselines and the critical test.**

1. Random review — floor.
2. Highest-risk-first (top-k by p̂) — the standard SIU queue.
3. Simple probability threshold — top-k in disguise (threshold sets k).
4. Calibrated probability threshold — same, with calibrated p̂; changes the *cut point* but not the *ranking*.
5. Uncertainty-based abstention (e.g., entropy/variance bands) — reviews the uncertain, automates the confident. With a budget, this selects a different set than top-k; it is optimal only under specific cost/accuracy assumptions and generally **loses to cost-optimal top-k** when the objective is expected cost.
6. Cost-aware policy — threshold on expected cost `p̂·C_FN vs (1−p̂)·C_FP`; with calibrated p̂ this is the Bayes-optimal single-threshold policy, and with a budget it is top-k by expected cost.
7. Conformal / risk-controlled methods — provide finite-sample guarantees on the *automated* region (coverage/error control), which the ad-hoc two-threshold policy cannot.

**Does the fancy method beat top-risk?** Under the paper's own objective (fixed budget, expected cost, humans assumed no-better-than-oracle), **the optimal review allocation is top-k by expected cost — and the "calibrated selective policy" is exactly a thresholding of expected cost.** A two-threshold policy (auto-clear low / review middle / auto-investigate high) differs from top-k only in the auto-investigate action, which adds value only if auto-investigating the highest-scoring providers is *cheaper or more effective* than human review — an assumption the proposal never grounds (auto-investigate against whom? with what consequence? fraud investigation is not an automated action in any real SIU). Without a modeled difference between "human reviews top-k" and "system auto-escalates top-j", the selective policy **cannot beat** top-k and will frequently tie. The honest expected outcome of the flagship experiment is a tie or a loss — which is exactly why the audit's own "if (2) equals (4)… the paper is still interesting as an audit" hedge exists. That hedge concedes the flagship.

**Consequence:** the paper's decision experiment is only publishable as part of a measurement story ("we measured that calibration/abstention machinery does not improve over top-k on these tables, and why"), not as a method win. And conformal baselines must be included because they are strictly stronger on the automated-region guarantee, the one place the proposal could plausibly claim a contribution.

---

# PART 11 — Calibration Attack

**When does calibration matter for the operational objective?**

- **Top-k review queue:** calibration is **irrelevant**. Only the ranking matters; recalibration is monotone (Platt/isotonic are monotone transforms for a single score) and cannot change the queue.
- **Fixed-threshold decisions** ("auto-investigate if p̂ > 0.9"): calibration matters — raw `class_weight=balanced` RF probabilities are not base-rate-calibrated, and with 9.35% labeled prevalence the threshold semantics are wrong. (The repo's own reliability plot demonstrates the miscalibration and then ignores it: `config.HIGH_RISK_THRESHOLD=0.6`, `fairness_audit` flags at 0.5.)
- **Expected-cost computation** (threshold = C_FP/(C_FP+C_FN)): calibration matters, and the effect is a *shift of the cut point*, i.e., a different k in top-k — still not a different set family for single-score policies.
- **Multi-action policies with probability-consuming rules** (auto-clear AND auto-investigate): calibration matters for both bands.

**So the empirical requirement is precise:** the paper must exhibit a decision quantity that changes when p̂ is replaced by calibrated p̂ and improves when it does. If the only thing that changes is the value of k, calibration is decorative for the stated objective. The audit's own experimental plan does not require this demonstration — another reason the flagship as designed would come back "this is thresholding + calibration on public data" from reviewers (the audit's own words in §9).

**Calibration hygiene for the rebuild:** fit calibrators **only on a held-out calibration fold** (the repo currently has none — CV is on concatenated train+test); report ECE (15-bin and equal-mass), MCE, calibration slope/intercept, and Brier skill vs prevalence; use Platt and isotonic (and temperature only if a neural model is added); and report per-cohort (state/specialty) reliability. No calibration leakage.

---

# PART 12 — Statistical Rigor

**Minimum defensible protocol:**

- Multiple temporal folds / rolling year-pairs (the multi-year PUF design), not one 366-day split.
- Bootstrap CIs (≥1,000 resamples, cluster by provider) for every headline number; paired bootstrap for policy-cost differences.
- DeLong or permutation tests for AUC differences vs the volume baseline (the 0.9526 vs 0.9375 comparison is exactly the test that decides the audit's H1).
- ECE with bootstrap CIs; reliability per subgroup.
- Pre-registered cost grid, budget grid, and split protocol (an OSF-style card, given the audit's own "pre-register the audit checks" suggestion).
- Ablations: volume features off; graph features off/leak-free; calibration on/off; two-tier vs three-tier.
- Subgroup evaluation: state, specialty, entity type, panel composition.
- Missingness robustness (the imputation leak fixed first).
- No "significant" claims where power fails — with n⁺=25–207 LEIE positives, most subgroup statistics **cannot** be claimed; report intervals and effects, not p<0.05 theater. Do not run 5-fold CV on concatenated train+test.

**Can the dataset support valid inference?** Kaggle: descriptive/measurement claims yes (n=5,410, 506 positives); inferential claims about fraud no (constructed labels). Part B+LEIE: ranking comparisons possible across pooled years; calibration/ECE and selective-coverage curves effectively **no** at 0.01% prevalence. CMS NH: inference possible but about quality/enforcement circularity, not FWA. The protocol must match claim strength to table capacity.

---

# PART 13 — Distribution Shift

**Does meaningful shift exist?** In the current repo the measured "shift" is truncation (PSI 1.25 on volume), not concept drift — and it is *self-inflicted* by the split. Genuine shift will exist in multi-year PUF across: year (coding/reimbursement changes — e.g., E/M coding overhaul 2021, telehealth surge 2020), specialty mix, geography, reimbursement regime (Sequestration, PFS updates), and enforcement environment (OIG priorities change by administration). Whether it is *learnable* shift is an empirical question the current repo cannot answer.

**Should the paper pivot to "calibration under temporal distribution shift"?** It is a **stronger question than generic calibration**, and it matches the repo's honest assets (PSI, temporal split, reliability plots) and Yue Ning's OOD work. But it collides with a mature literature (Ovadia 2019; online/longitudinal recalibration; model-shift evaluation in clinical ML). As a *frame* for the measurement paper — "operating points chosen in year t fail in year t+1, and here is the magnitude on public FWA tables" — it is a genuinely useful empirical contribution. As a headline "we study calibration under shift" paper, it is generic. **Recommendation: adopt shift as the measurement paper's third experiment block and its discussion frame, not its title.**

---

# PART 14 — LLM Contribution: Keep or Kill?

**REMOVE FROM PAPER.**

- **Unique predictive information?** No. The LLM never touches the model loop; scores come from sklearn; LLM output is not a feature.
- **Meaningful unstructured evidence?** No. Inputs are a synthetic policy corpus and template-derived indicator strings; there are no real claim notes anywhere.
- **Real textual claim evidence?** No. `data/documents/claim_*.txt` are generated boilerplate; `policy_rules.txt` is synthetic.
- **Independently evaluated explanations?** No evaluation of any kind exists.
- **Improves decisions?** Unmeasurable and untested.
- **Merely generating rationales?** Worse: the committed artifact shows **verbatim few-shot regurgitation** ("fifteen times", "top-20") that contradicts the same packet's structured numbers (23.1×). It is not generating case-specific rationales; it is copying the prompt's example.
- **Hallucination risk without benefit?** Yes — the exact failure mode is already committed to `outputs/`, where any reviewer can find it.

Including the LLM would convert a weakness into a liability and would be the single most attackable claim in the paper ("audit text is not evidence" — the audit's own Paper 3 insight). The one defensible use is a one-paragraph negative result in the limitations/discussion of the measurement paper: "we also tested a local LLM review-packet generator; it copied the few-shot exemplar verbatim, so we exclude LLM text from any decision claim." Keep it as a portfolio item and an interview anecdote, not a paper component. The repository name containing "GenAI" is not a scientific reason.

---

# PART 15 — Compare Three Possible Research Identities

Scoring 1–10 (novelty / methodological depth / dataset defensibility / feasibility / coherence / Stevens fit / professor-interest potential):

| Axis | **A. Insurance fraud/FWA prediction** | **B. Calibration-aware human-AI decision systems under review constraints** | **C. Temporal reliability & shift in provider-risk models** |
|---|---|---|---|
| Novelty | 2 | 3 (method) / 6 (measurement version) | 3 (generic) / 6 (measurement version) |
| Methodological depth | 2 | 5 | 5 |
| Dataset defensibility | 1 (synthetic + constructed labels) | 4 (data are a means; label critique is the point) | 4 |
| Feasibility | 8 (already done — but meaningless) | 6 (multi-year PUF + decision engine) | 7 (PSI/reliability machinery exists) |
| Paper coherence | 3 | 7 (measurement version) | 6 |
| Stevens faculty fit | 3 | 8 (Yue Ning, Violet Chen) | 8 (Yue Ning) |
| Professor-interest potential | 2 | 6 | 6 |
| **Composite** | **3.0** | **5.6 (6.3 as measurement)** | **5.6 (5.9 as measurement)** |

**Selection: B** — but only in its **measurement/audit form**: "calibration-aware decision machinery, evaluated honestly, shows that public FWA benchmarks and raw probabilities are unfit for the decision policies people want to hang on them." B-as-method (the Grok flagship) scores 3 on novelty; B-as-measurement scores 6 and is the only identity with a clean falsifiable claim, a real (if modest) literature gap, and matching Stevens faculty. C folds into B as its temporal block. A is dead.

---

# PART 16 — Professor Test

**Immediate reaction (as a Stevens professor, first 30 seconds of reading the email):**

*"0.95 AUC on the Kaggle provider-fraud set. I've seen this number. The labels on that set track billing volume — a high-reimbursement ranker gets 0.93 by itself. The underlying claims are CMS synthetic data. And 'calibrated selective prediction' — Mao et al. already did cost-sensitive deferral under workload constraints, and there's a cost-sensitive conformal HITL-abstention paper. Which part of this is yours? I'd need to see the volume baseline and the temporal protocol before anything else. The LLM review packet part — if the model is copying its own few-shot examples, that's a liability, not a contribution. If the honest finding is 'these benchmarks are volume and the decision machinery doesn't add value,' that's a measurement paper I can respect, though it's applied, not a theory contribution."*

**What Allen would need to show for me to take it seriously:**

1. The volume-only baseline table (single-feature AUC next to every model) — if `total_reimbursed` alone is ≥0.93, say so in the abstract.
2. A leak-free protocol: per-fold graph features, per-fold percentiles, no full-table imputation, no CV-on-test.
3. Multi-year CMS PUF ⋈ LEIE with fraud-type-filtered, `EXCLDATE`-windowed labels and pre-exclusion-only utilization — not the 25-positive single-year cut.
4. The decision experiment as a **dominance map** over cost ratios × budgets, with conformal and top-k baselines, reporting where the fancy policy *loses*.
5. One honest negative result in the abstract (e.g., "calibration does not change the review queue; here is when it would").
6. No LLM claims, or a measured failure as a limitation.

---

# PART 17 — Stevens Fit Verification (independent, current)

Verified against current Stevens sources (researchwith.stevens.edu, personal sites, dblp, profiles) in this session. Maximum 3 strong + 3 secondary; no padding.

| Faculty | School/Dept | Current research | Exact overlap with the *pivoted* paper | Fit /10 |
|---|---|---|---|---|
| **Yue Ning** (strong) | School of Computing (Assoc. Prof.) | Temporal/graph ML for predictive healthcare and finance; OOD generalization (DeCaf, AISTATS 2025); interpretable knowledge-enhanced healthcare prediction (EMNLP 2025); NSF CAREER on interpretable temporal events | Use-inspired healthcare risk models; reliability under shift; "no black boxes" decision instrumentation; her lab's OOD work matches the shift block | **9** |
| **Violet (Xinying) Chen** (strong) | School of Business (Asst. Prof.) | Fairness in optimization; local causal discovery for discrimination (AAAI 2025); group fairness via social-welfare optimization (CPAIOR 2024 best paper) | Review budget is a scarce-resource allocation with group-wise error costs; she already co-authors with Yue Ning (dblp joint paper) | **7.5** |
| **Denghui Zhang** (strong, conditional) | School of Business (Asst. Prof.); SIAI/CRAFT | Trustworthy GenAI; LLM safety; FinMem/FinCon; regulation-aware financial LLM agents | Only if the paper keeps a *small*, rigor-first "we measured an LLM and it failed attribution" note; otherwise no overlap with an sklearn measurement paper | **7** (with LLM note) / **5** (without) |
| Onur Asan (secondary) | Systems Engineering (Assoc. Prof.) | Human factors; clinician trust in AI; decision aids | Escalation/trust framing only; he does human-subjects work — a vignette study would be required | **6** |
| Steve Y. Yang (secondary) | School of Business (FinTech) | Market surveillance, spoofing, unstructured-data financial fraud | Fraud + review queues, different market | **6** |
| Samantha Kleinberg (secondary) | Computer Science (Prof., Farber Chair) | Causal inference; how causal information changes human decisions | Conceptual only; needs human experiments and causal structure | **5.5** |

Downgrades/removals vs the Grok audit: **Feng Mai — removed (verified at University of Iowa)**; Onur Asan 7→6 (no human study exists); Steve Yang 6.5→6; Denghui Zhang kept but flagged conditional (the audit's own 6/10-without-LLM logic applies to the pivot, which drops the LLM). Yue Ning remains the primary target and is the one professor who would engage with the *measurement* paper as-is.

---

# PART 18 — Hostile Review (simulated, of the proposed future paper as executed competently)

## Summary
The paper trains provider-level fraud-risk models on the public Kaggle provider-fraud benchmark, reports near-0.95 AUC, and proposes a calibrated selective-prediction policy with cost-sensitive escalation under review budgets, validated temporally on CMS–LEIE data.

## Strengths
1. The decision-facing evaluation instinct (Brier, PR-AUC, threshold sweeps, temporal splits, PSI) is above the field's median.
2. The paper's own audit apparatus is honest enough to expose the volume baseline gap.
3. Multi-table label-ontology separation (Kaggle vs CMS quality vs LEIE) is the right instinct.

## Major Weaknesses
1. **The core benchmark is not a fraud dataset.** The Kaggle table is CMS DE-SynPUF synthetic claims with undocumented, volume-correlated `PotentialFraud` labels; a single reimbursement column achieves 0.9375 AUC vs the model's 0.9526. The paper's "detection" numbers describe a revenue ranker. The submission never establishes label provenance, which it must.
2. **The claimed method combination is prior art.** Cost-sensitive learning-to-defer with workload constraints (Mao et al. 2024) and cost-sensitive conformal HITL abstention (2026) already cover calibration-aware, budget-constrained, asymmetric-cost abstention, with guarantees the proposed ad-hoc two-threshold policy lacks. No comparison against these baselines is provided.
3. **The central claim is at risk of being vacuous.** Under the stated objective (fixed budget, expected cost), the optimal policy is top-k by expected cost; the proposed policy can only tie it absent an unmodeled benefit of "auto-investigate". The paper must either model that action's distinct economics or the headline result is pre-determined.
4. **The temporal protocol is confounded.** The Kaggle "temporal" split is a 366-day median-date cut with train/test volume means of 123 vs 23 — truncation, not shift — and PSI 1.25 on volume is a symptom. The proposed year-forward CMS design is never actually executed.
5. **LEIE construct validity.** Labels use all exclusion types, no exclusion-date windowing, and current-year billing for events that may precede or preclude billing. The paper predicts enforcement visibility, not fraud, and does not say so.

## Minor Weaknesses
- Committed artifacts disagree with the manuscript numbers (0.9526 vs 0.9535; PR-AUC 0.018 vs 0.0004–0.0007; CMS label rate 22.55% vs 21.5%) — the paper must freeze one run.
- Cost ratio 10× is asserted without grounding; budgets 1–20% are asserted without operational evidence (Medicare reviews <1% of claims).
- No conformal baseline; no paired statistical tests; calibration fit on contaminated CV folds.

## Questions for Authors
1. Where do the `PotentialFraud` labels come from? Please demonstrate they are not a function of the features.
2. Why should a calibrated two-threshold policy beat top-k-by-expected-cost under your own objective?
3. What fraction of the 25/207 LEIE positives post-date their billing year, and how many bill at all after exclusion?
4. Which operating point survives the full cost-ratio × budget grid — and on which dataset?

## Reproducibility Concerns
Raw Kaggle files require manual download; models depend on run order (graph features overwrite the committed table in place); artifacts are regenerated non-deterministically across commits; no frozen experiment config or seed manifest beyond seed 42.

## Ethical / Domain Concerns
Describing exclusion-risk prediction as "fraud detection" can drive payer-side enforcement actions against providers from synthetic-label patterns; fairness audit shows 505/506 positives on majority-White panels (a label artifact), and any deployed version of this queue inherits that distortion.

## Novelty Score
**3 / 10**

## Technical Quality
**5 / 10**

## Empirical Quality
**5 / 10**

## Significance
**4 / 10**

## Overall Recommendation
**Weak Reject** (as proposed). If re-framed as a measurement/reproducibility audit — "the dominant public FWA benchmark is synthetic and volume-labeled; standard baselines erase its AUC; decision machinery adds little on real LEIE labels" — the same experiments could reach **Borderline/Weak Accept** at an applied or reproducibility venue.

---

# PART 19 — What Would Change My Mind?

The flagship proposal would be reconsidered if, in a pre-registered rebuild, ALL of the following hold:

1. **Label provenance is established or replaced.** Either documentation proves `PotentialFraud` was not derived from the feature columns, or the Kaggle arm is re-labeled as a constructed-label benchmark and the paper's claims restricted accordingly.
2. **The volume gap is confronted head-on.** Leak-free models' incremental AUC over `total_reimbursed` alone is reported in the abstract; any claim survives only on the residual signal.
3. **The selective policy materially beats top-k.** On multi-year PUF+LEIE (fraud-type-filtered, `EXCLDATE`-windowed, pre-exclusion billing), across ≥3 temporal cohorts and budgets {0.5%, 1%, 2%, 5%, 10%, 20%}, the calibrated two-threshold policy reduces expected cost vs highest-risk-first by a margin outside paired-bootstrap noise **and** vs a conformal risk-control baseline with matched coverage — for a majority of C_FN/C_FP ∈ {1…100}.
4. **Calibration demonstrably changes a decision quantity.** The paper exhibits a concrete operational quantity (automated-error rate on the auto-decided band, or realized cost at a fixed nominal threshold) that improves under validation-fit calibration and does not merely shift k.
5. **A genuinely new element exists.** One of: (a) a fraud-specific abstention theory result; (b) a validated model of the auto-investigate action's economics; or (c) a large-scale documented measurement that changes how the community uses a named benchmark (this is the pivot).

If (2) is confirmed and (3) fails — the most likely outcome — the flagship dies and the measurement paper stands: **"Public FWA benchmarks reward volume, not fraud; decision-policy machinery adds little under honest protocols."**

---

# PART 20 — Final Decision

## PIVOT

The repository contains a genuine research asset — rare honest evaluation machinery (Brier/log-loss/reliability/temporal/PSI), three public-table pipelines, and a fully documented case study of benchmark inflation — but the Grok audit's flagship framing ("calibration-aware selective prediction and cost-sensitive escalation" as the contribution) is wrong on two independent grounds: the method combination is prior art (cost-sensitive deferral with workload constraints; cost-sensitive conformal abstention), and the flagship dataset is CMS synthetic claims with volume-derived labels, on which the "model" adds ~0.015 AUC over a single column. The defensible paper is the audit's own Paper 2: a measurement/reliability audit of public FWA benchmarks, with the calibration/selective-prediction/cost analysis as one experiment block (expected outcome: a clean negative result), the temporal-shift analysis as the discussion frame, and the LLM as a one-paragraph documented failure. Reuse of the repo rises to ~40% under that pivot. This remains an applied/measurement paper, suitable for applied-ML, health-informatics, or reproducibility venues and for Stevens outreach to Yue Ning — not a methods paper, and not a fraud-detection paper.

---

# COMPARISON AGAINST THE GROK AUDIT

### Where Grok was correct
- Every numeric claim about the repo verified (0.9526/0.9535 AUC, correlations, quintiles, 366-day window, train/test volume and fraud-rate divergence, CMS circularity correlations, Part B n⁺=25/PR-AUC≈0.0007, LEIE 83,256/8,429, graph transductive leakage, CV-on-concatenated-data, LLM exemplar copy, synthetic policy/feedback, fairness 505/506, git portfolio purpose).
- The kill list (no "LLM fraud detector", no "SOTA AUC", no "CMS NH as FWA", no synthetic HITL) — all correct.
- The diagnosis that the CMS path is circular and the temporal split is truncation.
- The faculty list (verified; Feng Mai correctly removed).
- The overall stance that current artifacts are a portfolio, not a paper.

### Where Grok was too optimistic
- **Dataset:** "public educational extract of Medicare-style claims" — it is CMS **DE-SynPUF synthetic** data plus undocumented labels. Grok never established provenance; this is the largest single miss.
- **Novelty cell:** "not crowded: probability quality for SIU queueing; selective prediction with coverage–risk on LEIE-labeled Medicare; cost-sensitive three-action policies" — occupied by Mao et al. 2024 (cost-sensitive deferral, workload constraints), arXiv:2607.27143 (cost-sensitive conformal HITL abstention), arXiv:2509.18739 (selection strategies for fraud), arXiv:2601.05974 (optimizing human-machine interaction under constraints).
- **Verdict:** "GO, BUT REBUILD" for the flagship. The GO does not survive; only the audit (Paper 2) does.
- **Novelty scores** (5–6/10 for Paper 1): I score 3.
- **H4 framing** ("cross-dataset failure is an interesting result"): true only inside the audit framing, not as Paper 1's conclusion.

### Where Grok was too pessimistic
- **Paper 2's glamour** ("low glamour"): with the DE-SynPUF/label-construction discovery and the single-column 0.9375 baseline, the audit paper is the *strongest* honest paper available and has genuine citation potential in the reproducibility/benchmark-criticism literature.
- **35% reuse:** under the pivot, reuse is higher (~40–45%): the Kaggle audit tables, CMS pipeline, LEIE pipeline, PSI, calibration plots, and threshold sweep all carry over nearly unchanged.

### What Grok missed
1. The DE-SynPUF provenance of the Kaggle benchmark (the fatal finding).
2. The volume-only *baseline AUC* (0.9375 single-column vs 0.9526 model) — it reported correlations but never closed the loop into "the model adds 0.015".
3. The 2024–2026 cost-sensitive-deferral/conformal-abstention prior art that occupies the flagship cell.
4. Artifact inconsistencies: 0.9526 vs 0.9535; README "PR-AUC ≈ 0.018" vs committed 0.0004–0.0007 (25× off); CMS label rate 22.55% vs committed table 21.5%.
5. The full-table **imputation-median** leak (train and test imputed from the same table before splitting).
6. The "Medicare reviews <1% of claims" anchor for the review-budget question.
7. The CMS-LEIE "MEMORIAL MEDICAL CENTER" matches being a common-name collision (it reported the rows but underweighted how damning 3-of-4 identical generic names are).

### Whether the 35% reuse estimate is realistic
Yes for the flagship as proposed (30–40% is defensible). No for the pivot — the audit paper reuses ~40–45%.

### Whether "GO BUT REBUILD" survives red-team review
**PARTIALLY.** The diagnosis and the rebuild plan survive; the GO does not. The correct verdict is **PIVOT**: keep the repo as evidence-gathering machinery, demote Paper 1 to an experiment block, and write Paper 2 with the volume-baseline and label-provenance findings as the headline.

---

*End of red-team audit. No project source, data, or experiments were modified. This file is the only added artifact.*
