# PhD Paperability Audit

**Project:** Insurance FWA Risk Scoring & GenAI Claims Review System
**Owner:** Allen / Ao Xu
**Repository:** `Insurance-FWA-Risk-Scoring-GenAI-Claims-Review-System` (`bobaoxu2001`)
**Audit date:** 2026-08-16
**Auditor posture:** evidence-first; no fabricated results; no code changes

This report distinguishes three layers throughout:

- **EXISTS NOW** — verified in source, data, reports, or git history
- **COULD BE BUILT** — feasible extension of existing assets
- **WOULD BE REQUIRED FOR A PAPER** — needed for a defensible academic claim

---

# Research Verdict

**Paperability:** 5 / 10
**Novelty potential:** 5 / 10
**Current empirical rigor:** 3 / 10
**Data quality:** 4 / 10
**Stevens fit:** 7.5 / 10
**Estimated reuse of existing repo:** 35%
**Recommended direction:** Calibration-aware selective prediction and cost-sensitive escalation for provider-level insurance risk scoring
**Verdict:** **GO, BUT REBUILD CORE EXPERIMENTS**

The repository is a strong engineering portfolio and a weak scientific manuscript. It already contains more honest instrumentation than a typical fraud-detection demo (Brier score, log-loss, reliability diagrams, temporal split, PSI, threshold sweep, LEIE join). That is not the same as a paper. The headline AUC numbers are not a contribution. The GenAI layer is not evaluated. Two of the three “real” modeling tasks are scientifically compromised (Kaggle volume–label confounding; CMS quality-score leakage). The only academically defensible move is to stop claiming “we detect FWA” and start asking a decision question the literature still under-answers:

> Given imperfect public labels and unstable risk scores, when should an insurance risk model decide, abstain, or escalate — and is that policy better than a score threshold?

That question can be asked with the existing public datasets if the experiments are rebuilt. It cannot be answered by polishing the current README.

---

# 1. Executive verdict

**Do not turn the current repository into a paper as-is.**

The project is a recruiter-facing, end-to-end FWA analytics system. Git history and `resume_bullets.md` confirm that purpose: successive commits polish dashboard, README, interview talking points, and “scope freeze.” The scientific pieces that exist (calibration plot, temporal split, PSI, LEIE join) were added as production-ML garnish, not as a designed experimental program.

A paper is still possible. The reusable assets are:

1. A working provider-level feature pipeline on a widely used public claims table.
2. A second pipeline that joins Medicare Part B NPIs to HHS-OIG LEIE — the only task here with a real federal exclusion label.
3. Evaluation code that already computes Brier, log-loss, PR-AUC, and a threshold sweep.
4. A conceptual three-tier review stack (auto / review / investigate) that is currently a template, not an experiment.

What is **not** reusable as evidence:

- Random-split RF ROC-AUC 0.9526 on Kaggle.
- CMS Nursing Home “FWA” AUC 0.85, because the label is constructed from the same quality/enforcement family as the features.
- LLM review packets, because the model copies the few-shot example and there is no grounding evaluation.
- The “analyst feedback loop,” because dispositions are synthesized from the ground-truth label.

**Final decision:** `GO, BUT REBUILD CORE EXPERIMENTS`.

Not `GO`: the current results are not paper-ready.
Not `DO NOT TURN THIS INTO A PAPER`: the decision-policy question is real, the public data are usable if treated honestly, and Stevens has faculty whose current work overlaps that question.

---

# 2. Existing system reconstruction

## 2.1 What the repository actually is

A Python 3.9+ portfolio system with three modeling pipelines, a template/RAG review generator, a Streamlit dashboard, Docker, Makefile, and 48 pytest checks. Commit history (`ce71d04` → `c96da72`) shows a synthetic demo that was later upgraded to Kaggle, then CMS Nursing Home / OIG LEIE, then Medicare Part B ⋈ LEIE, then dashboard/Docker polish.

## 2.2 Directory map (EXISTS NOW)

| Path | Role |
|---|---|
| `src/provider_feature_engineering.py` | Kaggle claim → provider aggregation |
| `src/graph_features.py` | 5 bipartite-graph features, written in-place onto the provider table |
| `src/modeling.py` | LR / RF / GB or XGB / Isolation Forest; random or temporal split |
| `src/hyperparameter_tuning.py` | RandomizedSearchCV on PR-AUC |
| `src/cms_ltc_pipeline.py` | CMS Nursing Home quality/enforcement classifier |
| `src/medicare_partb_pipeline.py` | Part B billing ⋈ LEIE exclusion labels |
| `src/oig_leie_analysis.py` | LEIE descriptive stats + exclusion-code taxonomy |
| `src/rag_claim_review.py` | TF-IDF + template review packets |
| `src/llm_review.py` | MiniLM retrieval + flan-t5 summary |
| `src/explainability.py` | Feature importance / SHAP-if-installed |
| `src/fairness_audit.py` | Patient-panel 4/5ths-rule audit |
| `src/psi_drift.py` | PSI on chronological cut |
| `src/feedback_loop.py` | Synthetic analyst dispositions |
| `src/monitoring.py` | Data-quality charts |
| `src/synthetic_data_generation.py` | Leakage-aware synthetic fallback |
| `app.py` | Streamlit dashboard |
| `outputs/` | Saved models, figures, metrics, sample reviews |
| `tests/` | Structural + a few logic tests |
| `data/raw/` | Kaggle CSVs, CMS NH, LEIE, Part B |

## 2.3 Architectural reconstruction (supported by code)

The **Kaggle path**, which is the only complete end-to-end flow, is:

```
raw inpatient + outpatient + beneficiary CSVs
        → join on BeneID
        → provider-level aggregations (volume, $ , physicians, chronic conditions, duration, code diversity)
        → optional bipartite graph features (sharing, clustering, PageRank)
        → attach PotentialFraud label
        → LR / RF / GB(+XGB) + Isolation Forest
        → p̂ = P(fraud | provider features)
        → threshold → HIGH / MEDIUM / LOW
        → template or flan-t5 “review packet”
        → (dashboard) human looks at packet
```

This is **not** claim-level FWA scoring in the live path. Claim-level code (`preprocessing.py`, `feature_engineering.py`, synthetic claim documents) is a leftover demo mode.

The **CMS path** is a separate table:

```
CMS Nursing Home Provider Information
        → constructed flag = Abuse Icon ∨ SFF ∨ Fines≥5 ∨ Payment denials≥1
        → facility ratings, staffing, deficiencies, ownership
        → LR / RF / GB
        → p̂ = P(flag | facility features)
        → name-match against LEIE business names
```

The **Part B path** is:

```
Medicare Physician PUF 2023 ⋈ LEIE NPI set
        → excluded_for_fraud = (Rndrng_NPI ∈ LEIE)
        → billing + panel + ratio features
        → LR / RF / GB
        → p̂ = P(LEIE exclusion | 2023 billing)
```

## 2.4 What the system does **not** do (despite README language)

| Claim in README / resume | Evidence in repo |
|---|---|
| “GenAI claims review” | Template packets + a 2-sentence flan-t5 summary. No claim-note understanding. |
| “Human-in-the-loop” | No human study, no UI for dispositions, no real reviewer logs. |
| “Evidence grounding” | Retrieval over **synthetic** `policy_rules.txt` plus an OIG code glossary. |
| “Real LTC FWA model” | CMS labels are quality/enforcement, not fraud. |
| “Analyst feedback loop” | Dispositions sampled from `PotentialFraud` with 75% accuracy (`feedback_loop.py`). |
| “12-tab dashboard” | Dashboard exists; it is a presentation layer, not an experiment. |

---

# 3. Research asset inventory

Classification key:

- **A** Research asset — can support a paper if re-run honestly
- **B** Engineering asset — useful implementation, little novelty
- **C** Demo / prototype — works for screenshots, not for inference
- **D** Missing — required for a defensible paper

| Component | Class | Why |
|---|---|---|
| Kaggle provider feature table (5,410 × 32 + label) | **A / C** | Real public schema; label provenance weak; volume–label confounding is severe |
| Temporal split + PSI | **A** | Right *idea*; current cut is confounded by a 366-day window |
| Brier, log-loss, reliability diagram | **A** | Rare in student FWA repos; not analyzed as a research result |
| Threshold sweep CSV | **A** | Direct scaffold for selective prediction / cost curves |
| Medicare Part B ⋈ LEIE pipeline | **A** | Only credible fraud-ish label; n⁺ = 25 in the LTC run is too small |
| Graph features | **B / C** | Standard network aggregates; computed on the **full** graph (transductive leakage) |
| Isolation Forest baseline | **B** | Present, not evaluated with ranking metrics in the saved JSON |
| Hyperparameter search | **B** | +0.015 PR-AUC; not a contribution |
| CMS Nursing Home pipeline | **C** | Real data, invalid FWA label, feature–label leakage |
| CMS ↔ LEIE name match (4 rows) | **C** | 3 of 4 names are “MEMORIAL MEDICAL CENTER” |
| TF-IDF / MiniLM retrieval | **C** | Over synthetic policy text |
| flan-t5 review summaries | **C** | Copies few-shot example; no evaluation |
| Fairness 4/5ths audit | **C** | Descriptive; 505/506 fraud labels sit on majority-White panels |
| Synthetic feedback loop | **C** | Circular by construction |
| Streamlit / Docker / Makefile / CI | **B** | Reproducibility engineering, not science |
| Claim-level synthetic documents (50 `.txt`) | **C** | Generated boilerplate |
| Nested CV / statistical tests / ECE | **D** | Absent |
| Selective prediction / abstention experiment | **D** | Absent (thresholds exist, risk-coverage curves do not) |
| Cost-sensitive policy evaluation | **D** | Absent |
| Evidence-correctness labels | **D** | Absent |
| Real reviewer study | **D** | Absent |
| Multi-year temporal CMS/Part B protocol | **D** | Absent |
| Conformal / uncertainty beyond raw p̂ | **D** | Absent |
| LLM incremental-value experiment | **D** | Absent |

### Topic checklist requested in the brief

| Topic | Status |
|---|---|
| Fraud / waste / abuse detection | EXISTS as a product framing; scientifically it is provider classification on weak or proxy labels |
| Insurance claim risk scoring | EXISTS at **provider** level, not claim level, in the live path |
| Structured + unstructured fusion | DOES NOT EXIST. Text is synthetic and not used as a model feature |
| LLM-assisted claims reasoning | Prototype only |
| Textual evidence extraction | Missing as an evaluated task |
| Evidence grounding | Missing as an evaluated task |
| Probability estimation | EXISTS (`predict_proba`) |
| Confidence / calibration | Partially EXISTS (Brier, log-loss, diagram); ECE / recalibration / decision use missing |
| Uncertainty | Missing beyond raw probability |
| Explanations | Feature-importance bullets; not faithfulness-tested |
| Human review / escalation | Template language only |
| Abstention | Missing |
| Cost-sensitive decisions | Missing |
| FP / FN as operational quantities | Threshold table exists; costs do not |
| Imbalanced classification | Handled with `class_weight`; Part B is extreme |
| OOD / temporal validation | Attempted; current temporal design is flawed |
| Leakage controls | Partial (IDs dropped; `rule_based_risk_score` excluded). Graph and CMS leaks remain |

---

# 4. Dataset audit

## 4.1 Dataset 1 — Kaggle Healthcare Provider Fraud Detection Analysis

| Field | Evidence |
|---|---|
| Source | Kaggle, `rohitrox/healthcare-provider-fraud-detection-analysis`, CC0 |
| Files present | Train inpatient 40,474; outpatient 517,737; beneficiaries 138,556; provider labels 5,410 |
| Modeling table | `data/processed/provider_modeling_table.csv` — 5,410 × 35 |
| Labels | `PotentialFraud` Yes/No → 506 / 4,904 (9.35%) |
| Time span | Median claim dates 2008-12-25 to 2009-12-26 (**366 days**) |
| Public / synthetic / proprietary | Public educational extract of Medicare-style claims with anonymized IDs |
| Ground-truth credibility | **Low.** Label provenance is not documented in the Kaggle card beyond “potentially fraudulent providers.” It is not an adjudicated SIU outcome. |
| Licensing | CC0; reproducible if Kaggle remains hosted |

**Class-balance / difficulty.** 9.35% is an order of magnitude higher than operational FWA prevalence and higher than LEIE-labeled Medicare tables (typically ≪ 1%). This inflates ROC-AUC.

**Volume–label confounding (computed on the committed table).**

| Feature | corr(feature, PotentialFraud) |
|---|---:|
| `total_reimbursed` | 0.576 |
| `inpatient_claim_count` | 0.525 |
| `max_admission_duration` | 0.521 |
| `unique_beneficiaries` | 0.399 |
| `total_claims` | 0.374 |
| `provider_pagerank` | 0.361 |

Fraud rate by claim-volume quintile: **0.8% → 3.3% → 5.2% → 10.0% → 27.8%**.

A model that mostly ranks large inpatient billers will look excellent. That is the likely source of RF ROC-AUC 0.95, not a new representation of fraud.

**Other data defects (code-level).**

- `unique_beneficiaries` is the **sum** of inpatient-unique and outpatient-unique counts, not the set union (`provider_feature_engineering.py`). Beneficiaries appearing in both settings are double-counted.
- Graph features are built on **all** Train claims, then merged, then the table is split (`graph_features.py`). PageRank and clustering of a test provider use edges to train providers **and other test providers**. This is transductive leakage.
- `reimbursement_outlier_score` and `provider_volume_percentile` are computed on the **full** provider table before splitting.
- Temporal split uses each provider’s median claim date inside a one-year window. Train mean `total_claims` = 123 vs test = 23; train fraud rate 10.9% vs test 2.9%. The “temporal drop” is largely **right-truncation of late providers**, not a clean future-period test.

**Is this dataset sufficient for an academic claim?**
As the *sole* dataset for “we detect insurance fraud”: **no**.
As one public benchmark inside a reliability / decision-policy paper, with the confounding disclosed: **yes, marginally**.

## 4.2 Dataset 2 — CMS Nursing Home Provider Information

| Field | Evidence |
|---|---|
| Source | `data.cms.gov` Nursing Home Provider Information; downloader in `scripts/download_real_data.sh` |
| Size | 14,699 facilities |
| Label | `Abuse Icon==Y` OR SFF/SFF Candidate OR Fines≥5 OR Payment denials≥1 → 3,315 (22.55%) |
| Features | beds, occupancy, ownership, 5-star ratings, staffing hours, turnover, deficiency counts, chain size |

**This is not an FWA label.** Special Focus Facility status is assigned from health-inspection performance. Fines and payment denials are enforcement actions that follow inspection findings. Features include `rating_overall`, `rating_health`, `cycle1_deficiencies`, `cycle1_health_score`, `total_weighted_health`.

Computed correlations with the constructed flag:

| Feature | r |
|---|---:|
| `total_weighted_health` | 0.506 |
| `rating_health` | −0.463 |
| `rating_overall` | −0.436 |
| `cycle1_health_score` | 0.436 |
| `cycle1_deficiencies` | 0.371 |

Flagged facilities have mean overall rating **1.87** vs **3.34** for the rest. Predicting “CMS already flagged this home” from “CMS quality scores that generate those flags” is circular. The 0.85 AUC is expected, not impressive.

LEIE name overlap (`cms_ltc_leie_overlap.csv`): 4 rows. Three share the legal business name `MEMORIAL MEDICAL CENTER`. That is a common-name collision, not a verified exclusion match.

**Sufficient for an FWA paper?** No.
**Usable as a distribution-shift / proxy-label robustness check?** Yes, if relabeled honestly as *quality/enforcement prediction*.

## 4.3 Dataset 3 — HHS-OIG LEIE

| Field | Evidence |
|---|---|
| Source | `oig.hhs.gov` UPDATED.csv |
| Size | 83,256 exclusions; 8,429 unique NPIs; 1,818 LTC-relevant (HHA/SNF/Hospice/Nursing Firm) |
| Years | 1977–2026 |
| Ground truth | Real federal exclusions under SSA §1128 |

Credible **descriptive** resource. Not a modeling table by itself. Exclusion reasons mix program-related crime, patient abuse, license revocation, and kickbacks. Using “any LEIE” as “fraud” is standard in the Bauder/Khoshgoftaar line and is an approximation, not a claim-level adjudication.

## 4.4 Dataset 4 — Medicare Part B 2023 ⋈ LEIE

| Field | Evidence |
|---|---|
| Source | CMS Medicare Physician & Other Practitioners by Provider, CY 2023 ⋈ LEIE NPI |
| LTC subset | 193,290 rows, **25 positives** (0.0129%) |
| Full universe (README, not in committed metrics) | 1,259,343 / 207 |
| Features | 54 (volume, $ , panel demographics, chronic-condition %, ratios) |
| Saved metrics | RF ROC-AUC 0.8457, PR-AUC **0.0007**, F1 0.0 |

This is the only pipeline whose positive class is a real NPI on a federal exclusion list. It is also statistically almost empty in the LTC cut: 25 positives cannot support calibration diagrams, selective-prediction bands, or subgroup analysis.

**Scientific issues.**

- Survivorship: a provider excluded before 2023 often cannot bill in 2023. The 25 positives are a peculiar subset of “still-billing or recently-billing excluded NPIs.”
- Temporal mismatch: 2023 utilization is used to predict an exclusion that may have been imposed for earlier conduct.
- Extreme imbalance makes ROC-AUC misleading — the README already says this; the committed metrics are worse than the README’s remembered “PR-AUC ≈ 0.018.”

**Sufficient alone?** No.
**Necessary as a stress test in a rebuilt paper?** Yes.

## 4.5 Dataset 5 — Synthetic claims (fallback)

5,000 generated claims with a hidden `intent_to_defraud`. The rewrite in `synthetic_data_generation.py` is leakage-aware and explicitly targets AUC 0.82–0.92. Unusable for publication except as a toy ablation. The 50 `data/documents/claim_*.txt` files are generated clinical-note lookalikes.

## 4.6 Is the current data publication-grade?

**No, not for the claims the README wants to make.**

| Failure mode | Present? |
|---|---|
| Synthetic-data dependence for the *headline* Kaggle/CMS/Part B numbers | No |
| Synthetic dependence for RAG, feedback, claim documents | **Yes** |
| Trivial leakage (ID, label in features) | Mostly avoided |
| Target leakage | **Yes** — CMS ratings/deficiencies; full-table percentiles; full-graph PageRank |
| Post-outcome variables | CMS enforcement features / labels are contemporaneous |
| Duplicated providers | No (0 dup `Provider`, 0 dup `CCN`) |
| Train/test contamination | **Yes** — graph + global z-scores; CV on full data after test evaluation |
| Unrealistic labels | Kaggle `PotentialFraud`; CMS quality flag sold as FWA |
| Unrealistic class balance | Kaggle 9.35%; Part B 0.013% |
| Small-sample overclaiming | Part B LTC n⁺ = 25; temporal test has 31 fraud cases |

### Public datasets that could replace or supplement (not casual Kaggle shopping)

1. **CMS Medicare PUF Part B / Part D / DMEPOS + LEIE**, multi-year, following the Bauder–Khoshgoftaar–Hancock protocol (exclusion-type filter, pre-exclusion utilization only). This is the publication-standard public fraud table. Saturated for “another classifier”; still under-used for calibration, selective prediction, and cost.
2. **CMS Medicare Part B / Part D over several calendar years** (2018–2023+) for genuine temporal shift, not a 366-day median-date cut.
3. **CMS Open Payments** (Sunshine Act) as a *network / conflict* feature family — not as a label.
4. **CMS Nursing Home Compare** only if the paper’s claim is about *quality-enforcement prediction* or *proxy-label robustness*, never as FWA ground truth.
5. **SynPUF / CMS DE-SynPUF** if claim-line structure is needed and PUF is too coarse — weaker labels.
6. Do **not** add another Kaggle “healthcare fraud” CSV (there are several synthetic ones). They make the paper worse.

There is no public dataset with adjudicated private-insurer SIU outcomes and clinical notes. A paper that needs those must either partner or stay inside public-proxy honesty.

---

# 5. Modeling audit

## 5.1 Kaggle supervised models (`src/modeling.py`)

| Item | What exists |
|---|---|
| Task | Binary provider classification, `PotentialFraud` |
| Inputs | Numeric provider features; IDs and `median_claim_date` dropped; `rule_based_risk_score` excluded if present |
| Outputs | `predict_proba`[:, 1] treated as risk score |
| Models | Logistic Regression (`class_weight=balanced`), Random Forest (200 trees, depth 12, balanced), GradientBoosting or XGBoost, Isolation Forest (`contamination=0.08`) |
| Split | Default 80/20 stratified random, `RANDOM_SEED=42`. Optional chronological split on median claim date |
| Training | Single fit; no early stopping; no nested CV |
| Metrics | ROC-AUC, PR-AUC, P/R/F1, Brier, log-loss, 5-fold CV-AUC on the **concatenated** train+test |
| Calibration | Reliability diagram (`calibration_curve`, 10 quantile bins); **no ECE, no Platt/isotonic, no calibration slope/intercept** |
| Baselines | LR and Isolation Forest exist; no prevalence classifier, no “volume-only” baseline, no rules-only baseline in the metrics JSON |
| Statistical testing | None (no DeLong, no bootstrap CIs, no McNemar) |
| Reproducibility | Seeded; metrics JSON committed; raw Kaggle must be re-downloaded |

**Committed random-split numbers** (`outputs/reports/model_metrics.json`):

| Model | ROC-AUC | PR-AUC | F1 | Brier | Log-loss |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.9526 | 0.7343 | 0.6731 | 0.0421 | 0.1744 |
| Gradient Boosting | 0.9448 | 0.6479 | 0.6557 | 0.0457 | 0.1822 |
| Logistic Regression | 0.9286 | 0.7098 | 0.5611 | 0.1051 | 0.3832 |

**Committed temporal numbers** (`model_metrics_temporal.json`):

| Model | ROC-AUC | PR-AUC | F1 | Brier |
|---|---:|---:|---:|---:|
| Gradient Boosting | 0.8899 | 0.5529 | 0.5200 | 0.0183 |
| Random Forest | 0.8828 | 0.3921 | 0.4918 | 0.0221 |
| Logistic Regression | 0.8424 | 0.2905 | 0.3429 | 0.0764 |

`classification_report.txt` is from the **temporal** GB run (test n = 1,068, 31 fraud cases, fraud rate 2.90%). The file is overwritten by whichever split was run last.

**Are the scores probabilities suitable for decisions?**
They are sklearn `predict_proba` outputs. RF with `class_weight=balanced` is typically **not** calibrated to the base rate. The repo plots this and then ignores it operationally: flags use raw 0.5 / 0.6 thresholds (`fairness_audit.py` uses 0.5; `config.HIGH_RISK_THRESHOLD = 0.6`; `feedback_loop.py` uses 0.5). No experiment asks whether a calibrated probability changes the review queue.

**Missing probability-quality metrics:** ECE, MCE, calibration slope/intercept, reliability per subgroup, Brier skill score vs prevalence.

## 5.2 CMS and Part B models

Same sklearn trio, 80/20 stratified, PR-AUC model selection. CMS adds 5-fold CV on PR-AUC. Part B optionally 3-fold. **No Brier/log-loss in those JSONs.** No calibration plots for those pipelines.

Part B LTC: best PR-AUC 0.0007. That is not a deployable ranker; it is a demonstration that the join runs.

## 5.3 What “only accuracy/F1/AUC” would have meant

The Kaggle pipeline is **better than that**. It already records PR-AUC, Brier, log-loss, and a reliability diagram. The scientific failure is not missing those numbers. It is treating 0.95 AUC as the result, never decomposing *why* the score is high, and never using calibration as a decision input.

---

# 6. GenAI audit

## 6.1 Role of the LLM (EXISTS NOW)

Verified in `src/llm_review.py` and `src/rag_claim_review.py`:

| Role | Used? | How |
|---|---|---|
| Feature extraction | No | |
| Claim classification | No | |
| Risk scoring | No | Score comes from the sklearn model |
| Fraud reasoning | Cosmetic | 1–2 sentence summary |
| Explanation generation | Yes | Template bullets + optional LLM paragraph |
| Evidence extraction | Retrieval only | Query is hand-built from numeric thresholds |
| Decision recommendation | Template | Hard-coded HIGH/MEDIUM/LOW actions |
| Incremental predictive signal | No | LLM output is never fed back into the model |

Tiers:

- 0: TF-IDF + cosine on `policy_rules.txt` + `oig_exclusion_codes.txt`
- 1: `all-MiniLM-L6-v2` dense retrieval, same templates
- 2: same retrieval + `google/flan-t5-base` (header still says `flan-t5-small`) with `do_sample=False`

## 6.2 Smoking-gun grounding failure

`REVIEW_PROMPT` few-shot Example 1:

> “Provider's per-claim reimbursement is more than fifteen times the peer median, which violates the >200%-of-average threshold…”

Committed output `outputs/sample_reviews/review_PRV51560_llm.txt`:

> “Provider's per-claim reimbursement is more than fifteen times the peer median, which violates the >200%-of-average threshold for enhanced review. Recommend pulling the top-20 highest-reimbursement claims…”

The structured indicator on the **same page** says **23.1×** ($8,219 vs $356). The LLM copied the example, not the case. The README already admits flan-t5 “occasionally borrows wording from the in-context examples.” The committed artifact is worse than occasional borrowing: it is a verbatim example dump.

Policy text is synthetic. Retrieval queries are keyword soups (`"high inpatient billing ratio upcoding unnecessary services"`). Similarity scores ~0.40–0.50 on generic billing-rule chunks. There is no citation-level entailment check.

## 6.3 Is the LLM scientifically evaluated?

No.

Missing: faithfulness, hallucination rate, citation precision/recall, inter-run stability (even with greedy decoding, prompt sensitivity is untested), human usefulness, incremental AUC from text features, leakage of labels into prompts (not currently an issue because labels are not in the prompt).

There is no circular LLM-as-judge loop — because there is no LLM evaluation at all.

## 6.4 Research opportunity?

**Not with the current artifacts.** Evidence-grounded review *could* be a paper if Allen had real notes, real policy manuals, and gold evidence spans. He does not. Building that from synthetic LTC-style notes would be a toy and would be reviewed as such.

Keep a **small** LLM component only as a downstream explanation layer whose *factuality* is scored against structured indicators — a negative result (“small local LLMs copy few-shot examples and are unsafe for audit text”) is publishable as a short workshop note, not as the flagship.

---

# 7. Literature landscape

Focus: 2022–2026 plus foundational work. Vendor blogs excluded.

## 7.1 How crowded is “ML for insurance / Medicare fraud”?

Very. The public-data version of this project is a known genre:

- CMS PUF + LEIE labeling (Bauder, Khoshgoftaar, Hancock and students; many papers 2016–2024).
- Kaggle Healthcare Provider Fraud as a student/academic convenience set (Curtis et al. 2025 review; Yoo et al. GraphSAGE; multiple 2025 papers still using it).
- Surveys now exist specifically on health-insurance claim fraud ML (du Preez et al. 2025, *Artificial Intelligence in Medicine*).

A paper whose contribution is “RF/GB on provider features, AUC 0.95” will be desk-rejected or ignored. Graph features and SHAP on this Kaggle set are also occupied.

What is **not** crowded in this application:

- Probability **quality** (not ranking) for SIU queueing.
- Selective prediction / abstention with a coverage–risk curve on LEIE-labeled Medicare.
- Cost-sensitive **three-action** policies (auto-clear / review / investigate) with explicit C_FP, C_FN, C_H.
- Honest multi-dataset reliability: same protocol on Kaggle vs multi-year PUF+LEIE vs a non-fraud proxy (CMS NH).
- Human escalation with real reviewers (hard; not available here).

## 7.2 Fifteen-to-twenty-five most relevant papers

### Insurance / Medicare fraud

1. **Hancock, J.T., Bauder, R.A., Wang, H., Khoshgoftaar, T.M. (2023).** Explainable machine learning models for Medicare fraud detection. *Journal of Big Data* 10:154.
   - Problem: supervised Medicare fraud on CMS+LEIE, extreme imbalance.
   - Data: CMS PUF labeled with selected LEIE exclusion types.
   - Method: tree ensembles + explainability; emphasis on AUPRC over AUC.
   - Evaluation: AUPRC, AUC, sampling.
   - Contribution: current standard reference for “how to do public Medicare fraud ML.”
   - Limitation: still a detection paper, not a decision-policy paper.
   - Relation: Allen’s Part B pipeline is a thin, single-year, unfiltered-LEIE replica with n⁺ = 25.

2. **Bauder, R.A. & Khoshgoftaar, T.M. (2018–2020 series; foundational).** Medicare fraud detection using machine learning / LEIE labeling protocol. Various IEEE IRI / *Health Information Science* venues.
   - Problem: how to turn LEIE into provider-year labels.
   - Relation: Allen cites LEIE but does not implement the exclusion-type filter or pre-exclusion-window rule these papers established.

3. **du Preez, A., et al. (2025).** Fraud detection in healthcare claims using machine learning: a systematic review. *Artificial Intelligence in Medicine*.
   - Problem: map the field.
   - Finding: dominance of AUC/F1, public CMS/Kaggle data, little operational evaluation.
   - Relation: locates the gap Allen should occupy (decision-focused evaluation).

4. **Curtis, E.D., et al. (2025).** A review of distinct machine learning classifiers for healthcare fraud detection. *Journal of Big Data*.
   - Documents continued use of the Kaggle provider-fraud set and GraphSAGE variants; mixed gains over simple baselines.
   - Relation: kills “GNN on this Kaggle set” as Allen’s novelty.

5. **Mayaki, M.Z.A. & Riveill, M. (2022).** Multiple-input neural network autoencoder for Medicare fraud. (MINN-AE).
   - Deep model on CMS+LEIE; reports AUPRC.
   - Relation: baseline class for “deep vs trees,” not a direction to copy.

6. **Liang, Q., et al. (2024).** Enhancing Medicare fraud detection via SHAP + random undersampling. *IEEE ICTAI*.
   - Feature selection for CMS fraud.
   - Relation: explainability-for-AUC is saturated.

7. **Yoo, Y., et al. (as reviewed 2025).** GraphSAGE on the Kaggle provider-fraud graph.
   - F1 ~0.49 vs LR.
   - Relation: Allen’s 5 hand-crafted graph features are a weaker version of an already-published idea, and they leak.

### Calibration, uncertainty, selective prediction

8. **Guo, C., Pleiss, G., Sun, Y., Weinberger, K.Q. (2017).** On calibration of modern neural networks. *ICML*.
   - Foundational: high accuracy ≠ calibrated probabilities; temperature scaling.
   - Relation: Allen plots reliability and stops. A paper must treat calibration as the object of study.

9. **Naeini, M.P., Cooper, G., Hauskrecht, M. (2015).** Obtaining well-calibrated probabilities using Bayesian binning. *AAAI*. (ECE)
   - The metric Allen does not compute.

10. **Kompa, B., Snoek, J., Beam, A.L. (2021).** Second opinion needed: communicating uncertainty in medical machine learning. *npj Digital Medicine*.
    - Uncertainty → abstention in clinical ML.
    - Relation: closest high-stakes analogue to SIU escalation.

11. **Geifman, Y. & El-Yaniv, R. (2017).** Selective classification for deep neural networks. *NeurIPS*.
    - Coverage–risk formalism.
    - Relation: the experiment Allen’s threshold CSV is one step away from.

12. **Hendrickx, K., et al. (2024).** Machine learning with a reject option: a survey. *Machine Learning* / related survey literature.
    - Taxonomy of abstention.
    - Relation: Allen needs this framing, not a new rejector architecture.

13. **Ruggieri, S., et al. (2025).** Things machine learning models know that they don’t. *AAAI* (survey).
    - Abstention in high-stakes settings.
    - Relation: positions selective prediction as trustworthy-AI, which matches Stevens language.

14. **Angelopoulos, A.N. & Bates, S. (2023).** A gentle introduction to conformal prediction and distribution-free uncertainty quantification. *Foundations and Trends in ML* (tutorial lineage).
    - Finite-sample risk control.
    - Relation: optional upgrade of Allen’s third experiment; not required for v1.

15. **Silva Filho, T., et al. (2023).** Classifier calibration: a survey. *JMLR* / related.
    - Methods and metrics beyond Brier.
    - Relation: the methods section Allen does not yet have.

### Human–AI, escalation, cost

16. **Vaccaro, M., Almaatouq, A., Malone, T. (2024).** When combinations of humans and AI are useful. *Nature Human Behaviour*.
    - Complementarity is conditional.
    - Relation: a human study is out of reach; a **simulated** complementarity analysis (model vs volume baseline vs review-budget policy) is in reach.

17. **Asan, O., Bayrak, A.E., Choudhury, A. (2020).** Artificial intelligence and human trust in healthcare. *JMIR*.
    - Clinician trust, not automation rate.
    - Relation: Stevens faculty paper; use for escalation framing, not as a method to reimplement.

18. **Mozannar, H. & Sontag, D. (2020).** Consistent estimators for learning to defer to an expert. *ICML*.
    - Learning-to-defer.
    - Relation: stronger method than score thresholding; possible baseline in a rebuilt paper.

19. **Elkan, C. (2001).** The foundations of cost-sensitive learning. *IJCAI*.
    - Foundational cost-sensitive classification.
    - Relation: the expected-cost objective Allen should write down.

20. **Kou, G., et al. (2026).** Human–AI hybrid finance: from AI tools to decision systems. *Financial Innovation*.
    - Complementarity in finance is conditional on task, incentives, explanations.
    - Relation: venue-adjacent framing for a Stevens Business / CRAFT audience.

### Evidence-grounded LLMs (relevant only as a warning)

21. **Lewis, P., et al. (2020).** Retrieval-augmented generation. *NeurIPS*.
22. **Rashkin, H., et al. (2023).** Evaluating attribution / AIS. *ACL* lineage.
23. **Min, S., et al. (2023).** FActScore. *EMNLP*.
24. **Asai, A., et al. (2024).** Self-RAG. *ICLR*.
25. **Magesh, V., et al. (2024/25).** Hallucination-free? Reliability of AI legal research tools.
    - Relation: Allen’s flan-t5 packet fails the attribution tests these papers defined. Do not claim grounding.

### High-stakes reliability / shift

26. **Ovadia, Y., et al. (2019).** Can you trust your model’s uncertainty under dataset shift? *NeurIPS*.
27. **Wiles, O., et al. (2022) / related distribution-shift benchmarks.**
    - Relation: Allen’s PSI report is a credit-risk-style cousin; the temporal design must be fixed before citing this literature.

## 7.3 Implication

“LLM + insurance fraud detection” is **not** a contribution. The occupied cell is *detection accuracy on public CMS/Kaggle*. The open cell is *whether the resulting scores are usable as decision inputs under budget, shift, and label noise*.

---

# 8. Novelty matrix

| Candidate | Classification | Reason |
|---|---|---|
| **A. Probability calibration** | **Incremental**, potentially publishable as a *section*, not a title | Calibration of trees is known. Application to FWA queueing with Brier/ECE + decision impact is under-documented. Alone, too thin. |
| **B. LLM + structured hybrid** | **Already saturated / not supported** | No real text features; LLM is not in the predictive loop; “LLM for fraud” papers already exist. |
| **C. Evidence grounding** | **Not supported by current project** | Synthetic corpus; verbatim few-shot copy; no gold evidence. Would require a new data-creation project. |
| **D. Selective prediction / abstention** | **Potentially publishable with stronger experiments** | Formalism is old; application to provider-risk queues with public LEIE/Kaggle and a coverage–risk curve is still scarce. Feasible with current tables. |
| **E. Human escalation policy** | **Potentially publishable as simulation; not as HCI** | Three-tier policy + expected cost is doable. Real humans are not. Do not claim a human-AI study. |
| **F. Cost-sensitive decisions** | **Incremental**, strong *glue* | Necessary objective; not novel theory. Combined with D/E it becomes a paper. |
| **G. Distribution shift** | **Incremental / currently not supported as executed** | Right question; 366-day median-date split is not a shift experiment. Needs multi-year PUF. |
| “We built GenAI FWA detection” | **Already saturated** | Portfolio sentence, not a research sentence. |
| Graph features on Kaggle | **Already saturated + leaky** | GraphSAGE papers exist; current features use the full graph. |
| CMS NH as FWA | **Not supported** | Wrong label. |

**Kill list.**

- Do not write “an LLM-powered insurance fraud detector.”
- Do not write “we achieve SOTA AUC on Kaggle.”
- Do not write “real LTC FWA on CMS Nursing Home Compare.”
- Do not write “human-in-the-loop learning” from synthetic dispositions.
- Do not write “evidence-grounded RAG” from `policy_rules.txt`.

**Keep.**

- Calibration as a *measurement*, not a slogan.
- Abstention / review-budget as the primary dependent variable.
- Multi-dataset honesty (Kaggle easy / Part B brutal / CMS is a different task).
- Cost as the quantity a SIU manager would recognize.

---

# 9. Three candidate papers

## Paper 1 — Flagship

### Title

**When Should a Provider-Risk Model Abstain? Calibration-Aware Selective Prediction and Cost-Sensitive Escalation for Insurance Fraud Review**

### One-sentence contribution

Show that ranking metrics on public FWA tables overstate operational value, and that a calibrated selective-prediction policy (auto-clear / review / investigate) dominates a single score threshold under explicit review costs.

### Core research question

Given provider-level risk scores from standard models, can a coverage–risk / expected-cost policy decide *which claims/providers the model is allowed to act on* so that automated error is controlled while review budget is spent where uncertainty or loss is highest?

### Hypotheses

- H1: High ROC-AUC on Kaggle is largely recoverable from volume/$ features; a volume-only baseline closes most of the gap.
- H2: Raw `predict_proba` is miscalibrated; post-hoc calibration improves Brier/ECE and changes the optimal threshold.
- H3: For a fixed review budget, uncertainty-aware abstention achieves lower expected cost and lower automated FN than a single probability cutoff.
- H4: The same protocol degrades sharply on LEIE-labeled Part B (extreme imbalance) and cannot be transferred from Kaggle without retuning — i.e., “the model works” is dataset-contingent.

### Dataset requirements

- Kaggle provider table (existing), with graph features **recomputed inside each training fold**.
- Multi-year CMS Part B (or B+D) + LEIE using Bauder exclusion-type rules (must download; not the 25-positive LTC slice alone).
- CMS NH as a **named proxy-label** robustness set, not as FWA.

### Experimental design

1. Frozen protocol: model class, split, metrics, costs.
2. Baselines: prevalence, volume-only LR, full LR, RF/GB, Isolation Forest ranker.
3. Calibration: none vs Platt vs isotonic; report ECE, Brier, reliability.
4. Selective prediction: risk–coverage curve; automate only if p̂ < t_low or p̂ > t_high.
5. Cost: grid on (C_FN : C_FP : C_H); plot efficient frontier.
6. Shift: year-forward PUF; do **not** use the current 366-day median split as the main result.

### Baselines

Prevalence; volume/$ only; uncalibrated RF; calibrated RF; score-threshold automation; random review of the same budget.

### Metrics

PR-AUC, ROC-AUC **and** Brier, ECE, calibration slope; coverage, automated error, expected cost, review-precision; bootstrap CIs.

### Ablations

Volume features off; graph features off (and leak-free on); calibration on/off; two-tier vs three-tier policy.

### Robustness

Multi-year forward test; exclusion-type variants of LEIE; cost-ratio sensitivity; subgroup (state / specialty) ECE.

### Expected novelty

Applied decision-making / trustworthy ML. Not a new model. Novelty is the **evaluation claim** plus a clean negative result on transferring Kaggle operating points.

### Biggest scientific risk

Reviewers say “this is just thresholding + calibration on public data.” Mitigation: make H1 (volume baseline) and H4 (cross-dataset failure) the center, not another AUC table.

### Existing-repo reuse

~40% (feature code, model wrappers, threshold/Brier machinery, LEIE downloader).

### New engineering

Leak-free splits; multi-year PUF ingest; ECE + calibration module; risk–coverage + expected-cost engine; statistical tests. **No LLM required.**

### Effort

6–10 focused weeks for a workshop/short conference paper; 3–4 months for a journal-length version with multi-year PUF.

### Community / venue type

KDD ADS / DSAA / IEEE Big Data / *Journal of Big Data* / *Expert Systems with Applications* / FAccT workshop / AMIA informatics (if healthcare-operations framed). Not NeurIPS/ICML method-track.

---

## Paper 2 — Alternative

### Title

**Public Benchmarks Mislead Insurance Fraud Research: A Reliability Audit of Provider-Risk Models Across Kaggle, CMS–LEIE, and Quality-Proxy Labels**

### One-sentence contribution

A measurement paper showing that widely reported FWA AUCs collapse, or become circular, once volume baselines, temporal protocol, label definition, and calibration are standardized.

### Core research question

How much of published-style performance on public “healthcare fraud” tables survives an audit that (a) includes a volume baseline, (b) forbids graph/global leakage, (c) separates quality-enforcement labels from exclusion labels, and (d) reports probability quality?

### Hypotheses

- Kaggle SOTA-looking AUCs are mostly volume.
- CMS NH “FWA” models are predicting inspection/enforcement constructs already in the features.
- Part B+LEIE ranking is weak in PR space even when ROC looks acceptable.
- Calibration and prevalence differ so much across tables that a single threshold is meaningless.

### Dataset requirements

Same three public tables; plus at least one extra PUF year.

### Experimental design

One protocol card applied to every table. Pre-register the audit checks (leakage, baseline, label ontology, split).

### Baselines

Volume-only; uncalibrated trees; published numbers from Hancock 2023 as external reference (reimplemented, not copied).

### Metrics

Same as Paper 1, plus a “validity grade” per dataset.

### Ablations

Label definitions on LEIE (any exclusion vs fraud-coded exclusions).

### Robustness

Multiple random seeds; year holds.

### Expected novelty

A **critical measurement / reproducibility** paper. High citation potential if written without sneering; low glamour.

### Biggest scientific risk

Read as a blog post about Kaggle. Mitigation: implement the Bauder/Hancock protocol correctly so the audit speaks to the *serious* literature, not only student repos.

### Repo reuse

~30%.

### New engineering

Multi-year PUF; leak-free graphs; audit notebook that produces every table from a single config.

### Effort

8–12 weeks.

### Venue type

Reproducibility workshops; *Patterns*; *Journal of Big Data*; IEEE Big Data; maybe *Scientific Data* if releasing a cleaned benchmark.

---

## Paper 3 — Alternative (only if Allen insists on GenAI)

### Title

**Audit Text Is Not Evidence: Measuring Faithfulness of LLM Provider-Review Packets Conditioned on Structured Risk Indicators**

### One-sentence contribution

Show that retrieval-augmented, small-local-LLM review packets — the architecture this repo already ships — systematically fail attribution checks, including copying few-shot exemplars, and that faithfulness must be scored separately from detection AUC.

### Core research question

When an LLM is asked to write an SIU-style rationale from structured indicators plus retrieved policy chunks, how often is each sentence entailed by those inputs?

### Hypotheses

- Faithfulness ≪ fluency.
- Few-shot examples leak into outputs (already observed).
- Larger models reduce verbatim copy but not unsupported causal language (“upcoding,” “kickback”).
- Grounding constraints (extractive-only, checklist decoding) raise faithfulness and lower perceived usefulness.

### Dataset requirements

**Must create** a labeled set of (indicators, retrieved chunks, generated sentences, entailment labels). Can start from the existing 15+10 review files and expand. Still synthetic policy — must be disclosed. Without real notes this cannot be a claims-NLP paper.

### Experimental design

Generate reviews under prompt variants; human or strong-NLI annotation of sentence-level support; compare template vs flan-t5 vs a larger local model.

### Baselines

Template-only (tier 0); extractive quotes; flan-t5; one stronger model.

### Metrics

AIS / FActScore-style attribution; copy-from-exemplar rate; entity/number error rate. **Not** fraud AUC.

### Ablations

Remove few-shot; restrict decoding to quoted spans.

### Robustness

Prompt seeds; model sizes.

### Expected novelty

Small workshop contribution (trustworthy NLP / “NLP for social good”). The verbatim-copy finding is real and documentable **now**.

### Biggest scientific risk

Reviewers: “synthetic policy, toy model, known RAG failure.” Correct. Only worth writing as a *short* companion, never as the PhD-outreach flagship.

### Repo reuse

~25% (review generator).

### New engineering

Annotation protocol; faithfulness scorer; prompt variants.

### Effort

4–6 weeks for a workshop note.

### Venue type

ACL/EMNLP workshop on factuality; AAAI workshop on AI accountability; FAccT poster.

---

# 10. Weighted ranking

Weights: novelty 25%, feasibility 15%, empirical rigor potential 15%, Stevens fit 15%, Allen-background fit 10%, publication potential 10%, finish-before-outreach 10%.

Allen’s demonstrated background (from this repo + `resume_bullets.md`) is applied ML engineering, FWA domain framing, and portfolio communication — not theory, not HCI, not LLM alignment.

| Criterion | W | Paper 1 Selective/cost | Paper 2 Reliability audit | Paper 3 LLM faithfulness |
|---|---:|---:|---:|---:|
| Academic novelty | 0.25 | 6 | 6 | 4 |
| Feasibility with current assets | 0.15 | 7 | 7 | 5 |
| Empirical rigor potential | 0.15 | 8 | 8 | 6 |
| Stevens faculty fit | 0.15 | 8 | 7 | 8 |
| Fit with Allen’s background | 0.10 | 8 | 8 | 5 |
| Publication potential | 0.10 | 6 | 6 | 4 |
| Finish before PhD outreach | 0.10 | 7 | 6 | 7 |
| **Weighted total** | | **7.05** | **6.80** | **5.50** |

Paper 1 wins. Paper 2 is a close second and can be **Chapter 1 / first experiment block** of Paper 1 rather than a separate manuscript. Paper 3 is a side note.

---

# 11. Selected flagship research question

**Selected direction: Paper 1**, with Paper 2’s audit as the mandatory first experiment block.

**Flagship question (one paragraph).**

Provider-level insurance risk models are usually judged by ranking metrics on public tables whose labels are either educational (`PotentialFraud`), extremely sparse (LEIE), or not fraud at all (CMS quality/enforcement). Those metrics do not say whether the model’s probabilities are safe to automate on. The paper should ask: *under a fixed review budget and asymmetric error costs, does a calibrated selective-prediction policy — decide only when the score is extreme, escalate otherwise — reduce expected loss relative to “always rank and cut at a single threshold,” and does that conclusion survive a change of label definition and a year-forward split?*

This is **not** the originally proposed slogan “Auditable and Reliable AI for Insurance Claims Risk Assessment: Calibration, Evidence Grounding, and Human Escalation” as a three-headed program. Evidence grounding is dropped as a core claim. Human escalation is retained only as a **simulated policy**, not a user study. Calibration is retained as instrumentation.

---

# 12. Stevens faculty fit

Research was taken from current Stevens pages (SIAI affiliated faculty, individual profiles, CRAFT, and personal sites), August 2026. Feng Mai is **no longer at Stevens** (now University of Iowa) and is not a target.

## Primary target

### Yue Ning — Associate Professor, School of Computing

- **Themes:** graph/temporal ML, interpretable and use-inspired AI in **healthcare and finance**, OOD/causal decoupling (`DeCaf`, AISTATS 2025), knowledge-enhanced predictive healthcare (EMNLP 2025; ICML 2026 domain-adaptation paper), fairness in graphs/LLMs, NSF CAREER on interpretable multi-scope temporal events, NSF EAGER on medical knowledge + individual records.
- **Recent work to mention:** “No Black Boxes: Interpretable and Interactable Predictive Healthcare…” (EMNLP 2025); DeCaf OOD node classification (AISTATS 2025); ICML 2026 concept-grounded domain adaptation in predictive healthcare; earlier AAAI health-event prediction.
- **Overlap:** The flagship is use-inspired healthcare risk prediction + reliability under shift + interpretability of *decisions*, not a new GNN. Her lab already mixes health data, finance-adjacent forecasting, and “no black boxes.”
- **What Allen should mention:** leak-free temporal protocol; volume-baseline audit of a famous public FWA table; coverage–risk policy rather than AUC; willingness to recast CMS NH as a *different task*, not FWA.
- **Fit:** **9 / 10**
- **Why not 10:** she is a methods + health-records person; insurance SIU operations is adjacent, not her exact corpus.

## Primary-adjacent (if the letter emphasizes trustworthy GenAI / CRAFT)

### Denghui Zhang — Assistant Professor, School of Business; SIAI; CRAFT

- **Themes:** trustworthy GenAI, LLM safety/copyright, **AI agents for finance and other regulated settings**. NSF CRAFT award (2026) “Token-efficient Regulation-aware Financial LLM Agent.” FinMem / FinCon (IEEE TBD / NeurIPS 2024) with Suchow, Rong Liu, Khashanah.
- **Recent work:** FinCon (NeurIPS 2024); SafeSwitch (EMNLP 2025 Findings); “Beyond Reactive Safety: Risk-Aware LLM Alignment…” (ACL 2025 Findings); regulation-aware finance agents.
- **Overlap:** High if Allen keeps a *small*, rigorously evaluated reliability/safety story in a regulated financial domain. Low if the paper is purely sklearn selective prediction with no GenAI.
- **What to mention:** the committed flan-t5 **failure** (exemplar copy) as motivation for *not* deploying un-scored audit text; interest in regulation-aware abstention, not another trading agent.
- **Fit:** **8 / 10** for a hybrid letter; **6 / 10** if the flagship stays LLM-free.
- **Do not pretend** the current repo is a FinCon-style agent.

## Secondary targets

### Onur Asan — Associate Professor, Systems Engineering; Assoc. Chair for Graduate Studies

- **Themes:** human factors, clinician trust in AI, patient safety, decision aids (*JMIR* 2020 “AI and Human Trust in Healthcare”; reviews on AI and safety).
- **Overlap:** escalation, trust, “when should the human see the case.”
- **Gap:** he runs **human-subjects / socio-technical** work. Allen has no users. Only contact him if willing to add a small vignette study later.
- **Fit:** **7 / 10** (secondary). Plausible if the PhD is in Systems / healthcare sociotechnical, not if the first paper is a metrics audit.

### Violet (Xinying) Chen — Assistant Professor, School of Business

- **Themes:** fairness in optimization and ethical AI; outcome-centric fairness; AAAI 2025 local causal discovery for discrimination; CPAIOR 2024 best paper on group fairness via social-welfare optimization; NSF CMMI fairness in infrastructure.
- **Overlap:** cost-sensitive allocation of a scarce review budget is an allocation/fairness problem. The current 4/5ths audit is too crude to impress her; a budget-constrained policy with group-wise error costs would.
- **Fit:** **7 / 10** (secondary). Strong if the paper’s third experiment is *who gets reviewed*.

### Steve Y. Yang — Associate Professor, School of Business (FinTech)

- **Themes:** market microstructure, surveillance, spoofing, unstructured-data financial fraud (older CFTC / Stevens ignition grants).
- **Overlap:** fraud + review queues, but **markets**, not insurance claims.
- **Fit:** **6.5 / 10**. Plausible CRAFT/FE conversation; do not force insurance-claims into spoofing.

### Jordan W. Suchow — Assistant Professor, School of Business

- **Themes:** human, machine, and collective intelligence; FinMem/FinCon/InvestorBench with the CRAFT group.
- **Overlap:** human–AI decision systems in finance.
- **Fit:** **6.5 / 10**. Better for a later human study than for Paper 1.

### Samantha Kleinberg — Professor, Computer Science (Farber Chair)

- **Themes:** causal inference, time series, **how causal information changes human decisions** (2023 *Cognitive Research*; 2025 *Frontiers in Cognition*).
- **Overlap:** explanations that change decisions — conceptually close, empirically far (she needs human experiments and causal structure).
- **Fit:** **6 / 10**. Do not lead with this repo.

## Weak / do-not-force

| Faculty | Why weak |
|---|---|
| Ionut Florescu | Stochastic processes / Hanlon Lab director; not this problem. |
| German Creamer | Risk analytics / FE teaching; weaker current overlap with FWA decision systems. |
| K.P. Subbalakshmi | Broader ML/security/health; only historical joint fraud-text grant with Yang. |
| Zachary Feinstein | Systemic risk / clearinghouses, not claims SIU. |
| Hui (Wendy) Wang | Computing PhD admin; privacy/data, not this application. |
| Feng Mai | **Left Stevens.** |

**Primary target:** Yue Ning.
**Plausible secondaries:** Denghui Zhang (CRAFT / trustworthy GenAI letter), Violet Chen (decision fairness), Onur Asan (escalation / trust, only with a human plan).

---

# 13. What would make a professor care?

### Weak

“I built a GenAI system for insurance claims fraud detection.”

This signals: Kaggle + Streamlit + a local LLM. Every lab has seen ten of these. Yue Ning’s students already publish on real clinical prediction and OOD. Zhang’s students write ICLR/EMNLP papers on LLM safety. A dashboard is not a research conversation.

### Research-worthy (defensible from *future* experiments, not from current metrics)

“Public FWA benchmarks reward models that rank high-volume providers. I am measuring when a calibrated model should refuse to decide. On the standard Kaggle provider table, a volume-only baseline captures most of the AUC; on multi-year CMS–LEIE the PR problem is extreme; a three-action policy (auto-clear / abstain-to-review / investigate) can be scored by expected cost at a fixed review budget. I want to treat insurance risk scores as decision inputs, not leaderboard entries.”

### The result that would get a reply

A single figure a skeptical professor can look at for 30 seconds:

**Expected cost vs review budget**, four curves: (1) random review, (2) uncalibrated score threshold, (3) calibrated selective prediction, (4) volume-only policy — on **two** datasets (Kaggle and year-forward Part B–LEIE), with bootstrap bands.

If curve (3) wins on both, that is a result.
If (3) wins only on Kaggle and **loses** on LEIE, that is a *better* result (H4).
If (2) equals (4), H1 is confirmed and the paper is still interesting as an audit.

No professor needs another 0.95 AUC.

---

# 14. Minimum publishable experiment plan

**No results are claimed below.** These are experiments to run, not findings.

## Experiment 1 — Primary predictive benchmark (the audit)

- **Hypothesis:** A volume/$ baseline recovers most ranking performance on Kaggle; LEIE-labeled Part B remains near-prevalence in PR space.
- **IV:** Feature set (volume-only / +clinical mix / +leak-free graph) × model class.
- **DV:** ROC-AUC, PR-AUC, recall@k, precision@k.
- **Controls:** same splits, same seed family, IDs held out, percentiles fit on train only.
- **Data:** Kaggle providers; multi-year Part B+LEIE (not 25-row LTC-only).
- **Baselines:** prevalence; volume-only LR; full LR; RF; GB; Isolation Forest (ranked).
- **Metrics:** AUC, AP, recall at 1%/5% review rate.
- **Stats:** 1,000× bootstrap CIs; DeLong or permutation test for AUC differences.
- **Figure/table:** Table 1 — performance by dataset × feature family. Figure 1 — PR curves with prevalence line.

## Experiment 2 — Calibration / uncertainty

- **Hypothesis:** Balanced RF probabilities are miscalibrated; isotonic/Platt reduces ECE and changes the cost-optimal threshold.
- **IV:** Calibration method (none / Platt / isotonic), fit on a validation fold.
- **DV:** Brier, ECE (15 bins + equal-mass), log-loss, calibration slope/intercept.
- **Controls:** same frozen model; calibration fit without test labels leakage.
- **Data:** same as Exp 1; **do not** use Part B LTC-25 for ECE (too few positives). Use full-universe or multi-year LEIE with enough positives, or report ECE only on Kaggle + pooled years.
- **Baselines:** raw p̂; temperature scaling if a net is added later.
- **Stats:** bootstrap ECE.
- **Figure:** reliability diagrams (the current PNG is the prototype) + ECE table.

## Experiment 3 — Human escalation / selective prediction (simulated)

- **Hypothesis:** For fixed review budget B, a two-threshold policy (auto-clear if p̂ < t_L, auto-investigate if p̂ > t_H, else human) achieves lower expected cost than a single threshold that sends the top-B scores to review.
- **IV:** Policy class (single cutoff / selective two-threshold / defer-to-volume / random).
- **DV:** expected cost C_FP·FP + C_FN·FN + C_H·n_review; automated error among non-reviewed; precision among investigated.
- **Controls:** same B; cost ratios pre-specified (e.g. C_FN/C_FP ∈ {5, 20, 50}); humans assumed oracle *and* 80%-accurate (sensitivity analysis). **Do not** use the current synthetic feedback file as if it were real.
- **Data:** Kaggle + Part B–LEIE.
- **Metrics:** risk–coverage curve; cost–budget curve.
- **Stats:** paired bootstrap on cost difference.
- **Figure:** the “professor figure” in §13.

## Experiment 4 — Evidence / explanation quality (optional, short)

- **Hypothesis:** flan-t5 review sentences are not entailed by structured indicators + retrieved chunks; template text is.
- **IV:** generator (template / flan-t5 / larger local model) × prompt (few-shot / no few-shot).
- **DV:** sentence-level supported / unsupported / exemplar-copy.
- **Controls:** frozen retrieval; annotator protocol.
- **Data:** existing review files + N new generations.
- **Metrics:** % supported; % exemplar-copy (already 1/1 on the inspected HIGH example).
- **Stats:** bootstrap over cases; Cohen’s κ if two annotators.
- **Table:** faithfulness by generator. **Do not** put this in the abstract as a fraud-detection result.

## Experiment 5 — Robustness / shift

- **Hypothesis:** Operating points chosen on year t fail on year t+1 for LEIE-labeled PUF; the current 366-day Kaggle “temporal” drop is mostly truncation, not concept drift.
- **IV:** split type (random / median-date / true year-forward) × dataset.
- **DV:** ΔPR-AUC, ΔECE, Δexpected cost of a frozen policy.
- **Controls:** same features; graph rebuilt on train-time edges only.
- **Data:** multi-year Part B; Kaggle only as a *negative control* for the median-date method.
- **Metrics:** PSI (already implemented) + performance shift + calibration shift.
- **Figure:** train-year vs test-year reliability; table of Δ.

**CMS NH** may appear only in Exp 5 as “proxy label / wrong-task transfer,” with the leakage correlation table included so reviewers see Allen found the problem first.

---

# 15. Paper outline

Provisional structure. Every section lists **evidence that still must be generated**.

1. **Abstract**
   - Needs: Exp 1–3 headline numbers; one sentence on cross-dataset disagreement. *Not yet available.*

2. **Introduction**
   - Needs: SIU budget framing; why AUC is the wrong success criterion; contribution list (audit + calibration + selective policy). Can be written now.

3. **Related Work**
   - Needs: nothing new from the repo. Write from §7. Separate detection literature from selective prediction / calibration / cost-sensitive learning.

4. **Problem Formulation**
   - Needs: formalize actions {auto-clear, review, investigate}, costs, coverage, risk. Can be written now. Must **not** claim a real human model.

5. **Data**
   - Needs: label ontology table (PotentialFraud vs LEIE-type vs CMS quality). Leakage disclosures (volume correlation, CMS r(rating, flag), graph-on-full-data). Year-forward PUF ingest **to be built**.

6. **Method**
   - Needs: leak-free feature protocol; calibration; two-threshold policy; cost estimator. Code exists in pieces; not as one experiment runner.

7. **Experimental Design**
   - Needs: pre-registered splits, cost grid, bootstrap plan. Not in repo.

8. **Results** (predictive audit)
   - Needs: Exp 1 table. Current `model_metrics.json` is **not** this table (no volume baseline, leaky graph, random split).

9. **Calibration / Decision Analysis**
   - Needs: Exp 2–3. Current calibration PNG and `threshold_analysis.csv` are drafts, not results.

10. **Robustness**
    - Needs: Exp 5 with real years. Current temporal JSON is confounded.

11. **Limitations**
    - Can be drafted now: no private SIU labels; no real notes; no human reviewers; LEIE ≠ paid-claim fraud; Kaggle label noise; no causal claim.

12. **Conclusion**
    - Needs: the actual winner of the cost–budget comparison.

---

# 16. Gap-to-paper roadmap

## P0 — Required for scientific validity

| Task | Objective | Likely files | Experiment | Difficulty | Scientific value |
|---|---|---|---|---|---|
| P0.1 Volume-only baseline | Prove or kill H1 | `src/modeling.py`, new `src/baselines.py` | Exp 1 | Low | High |
| P0.2 Leak-free features | Fit percentiles/z/graph on train only; fix `unique_beneficiaries` union | `provider_feature_engineering.py`, `graph_features.py`, `modeling.py` | Exp 1, 5 | Medium | High (validity) |
| P0.3 Honest label card | Stop calling CMS NH “FWA”; document LEIE types | new `docs/` + pipeline comments | All | Low | High |
| P0.4 Multi-year Part B+LEIE | Enough positives + forward split | `medicare_partb_pipeline.py`, download script | Exp 1, 2, 5 | Medium–High | High |
| P0.5 Discard synthetic feedback as evidence | Do not cite `feedback_loop_metrics.json` | paper text only | Exp 3 | Low | High |
| P0.6 Nested or at least held-out calibration fold | Stop CV-on-full-after-test | `modeling.py` | Exp 2 | Medium | High |

## P1 — Required for a convincing paper

| Task | Objective | Likely files | Experiment | Difficulty | Scientific value |
|---|---|---|---|---|---|
| P1.1 ECE + reliability + slope | Probability quality | new `src/calibration_eval.py` | Exp 2 | Medium | High |
| P1.2 Risk–coverage + cost engine | Actual contribution | new `src/decision_policy.py` | Exp 3 | Medium | High |
| P1.3 Bootstrap / DeLong | Error bars | eval script | Exp 1–3 | Medium | Medium |
| P1.4 Year-forward protocol | Replace median-date split as headline | modeling split code | Exp 5 | Medium | High |
| P1.5 Isolation Forest ranking metrics | Complete baseline column | `modeling.py` | Exp 1 | Low | Low–Med |
| P1.6 Cost-ratio sensitivity | Show policy not tuned to one C_FN | decision module | Exp 3 | Low | Medium |

## P2 — Nice to have

| Task | Objective | Likely files | Experiment | Difficulty | Scientific value |
|---|---|---|---|---|---|
| P2.1 Conformal / learning-to-defer | Stronger method baseline | new module | Exp 3 | High | Medium |
| P2.2 Sentence-level faithfulness labels | Optional GenAI note | `llm_review.py` + annotation | Exp 4 | Medium | Medium as workshop |
| P2.3 Fairness of review allocation | Group-wise cost | `fairness_audit.py` rewrite | add-on | Medium | Medium (Chen fit) |
| P2.4 Tiny vignette study | Real humans | new | later | High | High for Asan; not needed for v1 |
| P2.5 Dashboard policy tab | Visualization of cost curves | `app.py` | — | Low | Zero for the paper |

**Do not implement these in this audit phase.**

---

# 17. Critical risks

1. **Wrong unit of science.** The repo optimizes for “complete system.” Papers optimize for one falsifiable claim. Scope creep back into GenAI+fairness+graph+dashboard will kill the manuscript.
2. **Kaggle gravity.** 0.95 AUC is a trap. If it remains the first number in the abstract, the paper is dead.
3. **Part B emptiness.** If Allen does not move beyond 25 LTC positives, Exp 2–3 cannot be run credibly on “real fraud labels.”
4. **LEIE construct validity.** Exclusions ≠ contemporaneous billing fraud. Over-claiming here is how CMS+LEIE papers get attacked.
5. **Temporal illusion.** The current chronological split is a tutorial example of truncation bias (train 123 claims vs test 23; fraud 10.9% vs 2.9%).
6. **CMS leakage if left in the main table.** Reviewer 2 will notice ratings predicting SFF in ten minutes.
7. **Human-AI theater.** Synthetic 75%-accurate analysts are not a user study.
8. **LLM theater.** Exemplar-copy is already in `outputs/`. Any “grounded GenAI” sentence is impeachable from the public repo.
9. **Novelty ceiling.** Even a perfect execution of Paper 1 is applied/trustworthy-ML, not a new learning theory. That is acceptable for Stevens outreach; it is not a Nature paper.
10. **Time-to-outreach.** Rebuilding P0+P1 is weeks to months. Submitting the current README as a preprint would be net-negative for a PhD email.
11. **Identity of contribution.** If a professor asks “what did you show that Hancock 2023 did not?” the answer must be *decision policy + calibration + audit*, not *another ensemble*.

---

# 18. Final GO / NO-GO decision

# FINAL RECOMMENDATION

**`GO, BUT REBUILD CORE EXPERIMENTS`**

| Option | Decision |
|---|---|
| Publish the current repo as a research paper | **NO** |
| Use the current repo as the *codebase* for a decision-quality paper | **YES** |
| Lead with GenAI / evidence grounding | **NO** |
| Lead with Kaggle AUC | **NO** |
| Lead with selective prediction + cost + honest multi-dataset audit | **YES** |
| Contact Stevens faculty with the current README metrics | **NO** — contact only after Exp 1–3 exist, even as unpublished figures |
| Estimated reusable engineering | **~35%** |
| Estimated new science | **~65%** (protocol, baselines, calibration, policy, multi-year labels, statistics) |

**Paperability 5/10** means: a competent, skeptical student can produce a workshop-to-journal applied paper from this starting point. It does not mean the starting point is already a paper.

**Stevens fit 7.5/10** means: Yue Ning (and, with a different letter, Denghui Zhang / Violet Chen) can see a student in this project *after* the rebuild. They will not see one in “flan-t5 FWA dashboard.”

---

## Appendix A — Evidence index (traceability)

| Claim in this audit | Where verified |
|---|---|
| 5,410 providers, 506 fraud, 9.35% | `provider_modeling_table.csv`; Kaggle Train labels |
| Feature list / graph columns | same file; `graph_features.py` |
| Random-split metrics | `outputs/reports/model_metrics.json` |
| Temporal metrics / 31 test fraud | `model_metrics_temporal.json`; `classification_report.txt` |
| Brier/log-loss/reliability implemented | `src/modeling.py` `evaluate_models`, `plot_calibration` |
| CMS label logic and leakage features | `src/cms_ltc_pipeline.py` `build_label`, `build_features` |
| CMS metrics | `outputs/reports/cms_ltc_metrics.json` |
| CMS–LEIE 4 name matches | `outputs/reports/cms_ltc_leie_overlap.csv` |
| Part B 193,290 / 25 / PR-AUC 0.0007 | `medicare_partb_metrics.json`; modeling table |
| Feedback synthesized from labels | `src/feedback_loop.py` `synthesize_feedback` |
| LLM exemplar copy | `src/llm_review.py` `REVIEW_PROMPT`; `outputs/sample_reviews/review_PRV51560_llm.txt` |
| Policy text synthetic | `data/documents/policy_rules.txt`; README §4, §14 |
| Fairness 505/506 White-panel labels | `outputs/reports/fairness_audit_report.csv` |
| PSI volume shift | `outputs/reports/psi_drift_report.csv` |
| Date span 366 days; train/test volume 123 vs 23 | computed from `median_claim_date` |
| Volume–label r and quintile rates | computed from committed provider table |
| CMS rating–flag r | computed from committed CMS table |
| Graph built on all Train claims | `graph_features.py` `load_claims_for_graph` |
| CV on concatenated train+test | `modeling.py` `main` |
| Git purpose (portfolio polish) | `git log` `ce71d04`…`c96da72`; `resume_bullets.md` |

## Appendix B — What EXISTS vs COULD vs REQUIRED (one page)

| Item | EXISTS NOW | COULD BE BUILT | REQUIRED FOR PAPER |
|---|---|---|---|
| Provider feature pipeline | Yes | — | Yes (leak-free) |
| Volume baseline | No | Yes, quickly | Yes |
| Calibrated probabilities as object of study | Plot only | Yes | Yes |
| Selective / cost policy | Threshold CSV only | Yes | Yes |
| Multi-year LEIE protocol | Single-year, 25 positives | Yes | Yes |
| LLM faithfulness study | One damning example | Yes | No (optional) |
| Real human reviewers | No | Only with new study | No for v1 |
| Real claim notes | No | No (no public source) | No if GenAI is dropped |
| SOTA detector | Claimed, not real | Not a goal | Must not claim |

---

*End of audit. No project source, data, or experiments were modified. This file is the only added artifact.*
