# Final Paper Audit — Independent Verification & Decision Record

**Auditor role:** FINAL independent research audit (Part 1–20 of the mandate).
**Date:** 2026-08-16 (same session as the frozen experiments).
**Posture:** no new models were trained; no experiment artifact was modified; all headline
numbers were recomputed independently from machine-readable artifacts.
**Repository evidence overrides all narrative text.** Every number below was recomputed from
frozen predictions, frozen labels, frozen manifests, or the raw modeling table — not taken
from the markdown.

---

## PART 1 — Result Reproduction Audit

Method: independent Python recomputation (sklearn 1.9.0, the frozen research venv).

### Experiment 0 (recomputed from `data/processed/provider_modeling_table.csv`)

| Headline value | Documented | Independently recomputed | Verdict |
|---|---:|---:|---|
| RF (F3) AUROC | 0.9501 | 0.950136756795 | **VERIFIED** (frozen 0.9501367567949454) |
| `total_reimbursed` ranker AUROC | 0.9394 | 0.939418253752 | **VERIFIED** |
| Delta | 0.0107 | 0.010719 | **VERIFIED** |
| Recovery | 98.87% | 0.988719 | **VERIFIED** |
| Paired Δ 95% CI | [−0.0049, 0.0273] | [−0.004926, 0.027317] | **VERIFIED** (exact `RandomState(42)` replication) |
| Split integrity | 4328/1082, 101 test positives | identical | **VERIFIED** |
| Historical RF 0.9526 reproduction gap | 0.0025 < 0.010 | 0.002463 | **VERIFIED** |

### Experiment 1 (recomputed with frozen F0–F3 feature sets, same split)

| Headline value | Documented | Independently recomputed | Verdict |
|---|---:|---:|---|
| F0 AUROC | 0.9245 | 0.924486 | **VERIFIED** |
| F1 AUROC | 0.9437 | 0.943733 | **VERIFIED** |
| F2 AUROC | 0.9483 | 0.948280 | **VERIFIED** |
| F3 AUROC | 0.9501 | 0.950137 | **VERIFIED** |
| F2 − F0 incremental | 0.0238, CI [0.0122, 0.0373] | 0.023794 | **VERIFIED** (CI machinery exactly replicated on Exp 0) |
| Within-volume F3 AUROC | 0.8369 (Q1–Q4, n=871, 16 pos) | 0.836879; drop 0.113258 | **VERIFIED** |
| Top-quintile F3 AUROC | 0.8782 | 0.878151 | **VERIFIED** |
| Gate B1 | PARTIAL (H1A PASS, H1B FAIL) | identical under frozen rule | **VERIFIED** |

### Experiment 2 (recomputed from frozen score pickles)

| Quantity | Documented | Independently recomputed | Verdict |
|---|---:|---:|---|
| C2024 n / positives / prevalence | 1,296,703 / 23 / 0.0018% | 1,296,703 / 23 / 1.7737e-5 | **VERIFIED** |
| M0 | AUPRC 1.77e-5, lift 1.00, AUROC 0.5000 | identical | **VERIFIED** |
| M1 | AUPRC 1.64e-5, lift 0.93, AUROC 0.4527 | identical | **VERIFIED** |
| M2 | AUPRC 2.95e-5, lift 1.66, AUROC 0.6526 | identical | **VERIFIED** |
| M3 | AUPRC 5.90e-5, lift 3.33, AUROC 0.7157 | identical | **VERIFIED** |
| M4 | AUPRC 5.28e-5, lift 2.98, AUROC 0.7055 | identical | **VERIFIED** |
| M5 | AUPRC 5.52e-5, lift 3.11, AUROC 0.6825 | identical | **VERIFIED** |
| M6 | AUPRC 5.28e-5, lift 2.98, AUROC 0.7055 | identical | **VERIFIED** |
| M5 bootstrap CI | AUPRC [2.82e-5, 1.63e-4]; AUROC [0.5767, 0.7755]; lift [1.59, 9.20] | **exact** (same `RandomState(42)` stream) | **VERIFIED** |
| M3 bootstrap CI | AUPRC [3.20e-5, 1.59e-4]; AUROC [0.6180, 0.8160]; lift [1.80, 8.94] | **exact** | **VERIFIED** |
| Pooled OOT (n=4,985,020, 107 pos), all M0–M6 | doc table | exact for all seven models | **VERIFIED** |
| Gate C | PARTIAL (basis C2024_M5_with_pooled_companion) | identical under frozen rule | **VERIFIED** |
| Outcome-versioning 2–16% omission | 1.9–16.0% (audit key); 1.55–11.81% (identity key) | CSV matches both tables | **VERIFIED** |

**Overall Part 1 verdict: every headline number is VERIFIED. Zero MISMATCH. Zero CANNOT VERIFY.**
No markdown/JSON/CSV contradiction was found anywhere.

---

## PART 2 — Final-Test Integrity

**FINAL_TEST_INTEGRITY = PASS**

Verified timeline (machine timestamps):

1. `pre_execution_manifest.json` — 07:06:12Z — `no_model_trained_yet: true`,
   `c2024_scores_computed: false`, feature-dictionary SHA-256 `8294c7ed…`.
2. `model_selection_lock.json` — 08:28:57Z — R1 C selected on C2019; VALIDATION C locked
   on C2022 (M2=10.0, M3=0.01, M4=0.1, M6=0.1); `c2024_used: false`;
   `c2024_metrics_inspected: false`.
3. `final_test_seal.json` — `FINAL_TEST_OPENED_AT 09:13:50Z` — records code hashes at open.
4. Run ended 13:59:34Z.

Checked independently (all PASS):

- **C2024 remained locked:** lock created before test open; C2024 marked unused in lock, seal,
  and final run manifest. ✓
- **Model selection completed before final-test scoring:** validation C-lock exists in the lock
  manifest with full grid detail; R3/FINAL entries record `selection.source: locked`. ✓
- **Final-test seal exists:** `final_test_seal.json` with timestamp and code hashes. ✓
- **Sealed code hashes match:** SHA-256 of all eight frozen `.py` files recomputed by the
  auditor and identical to the seal and to the lock. ✓
- **No post-test feature changes:** feature-dictionary SHA-256 `8294c7ed…` is identical in the
  pre-execution manifest, the model-selection lock, and the result record. ✓
- **No post-test model changes:** M0–M6 specs in the lock match the specs inside
  `experiment_2_results.json`. ✓
- **No post-test hyperparameter changes:** final-test `fit_meta` uses the locked C values. ✓
- **No Gate C modification:** `gate.py` hash matches the seal; the 0.65/0.80 AUROC and lift
  2/5 thresholds were written in `EXPERIMENT_2_SCOPE.md` §18.1/§19 before any result. ✓
- **No target modification:** frozen label files unchanged (e.g. C2024 Option-2 positives
  `5af7fdfa…`, 23 rows); washout lists match the freeze hashes. ✓
- Git tree: only `docs/` and `research/` untracked; production `src/`, `data/`, and all
  prior experiment artifacts untouched. ✓

Notes that do not affect the verdict: the "seal" is a hash-based manifest, not cryptographic
escrow; and the pre-2025 label sources are pre-registered Grade B (Internet Archive captures of
official OIG URLs). Both were disclosed before modeling and are provenance limitations, not
integrity failures.

---

## PART 3 — Statistical Reality Check (23 positives)

**What 23 positives can and cannot support.**

- AUROC with n+ = 23 and n− ≈ 1.3M is dominated by the 23 positives. Hanley–McNeil-type
  approximations put the SE of the M5 AUROC near 0.06–0.10; the frozen bootstrap agrees
  (M5 CI width ≈ 0.20 AUROC; M3 CI width ≈ 0.20). The intervals are honestly wide. ✓
- Point estimate vs evidence strength: **M3 AUROC 0.7157 is a point estimate with low
  precision.** The C2024 intervals for M2/M3/M4/M5 all overlap heavily; **no pairwise model
  comparison on C2024 is statistically separable**, and the paper must not claim one.
  "Best final-test model (M3)" is a nominal point-estimate label, not a tested superiority.
- What is defensible at 23 positives:
  (a) all fitted families rank above chance (M2/M3/M4/M5 AUROC CIs exclude 0.50; lift CIs
      exclude 1.0);
  (b) none comes close to benchmark-scale discrimination (all AUROC CIs lie below 0.82, and the
      benchmark values are ≈0.92–0.95);
  (c) ranking differences among families are a **pattern across cohorts**, not a tested
      contrast. The pattern (F1 ≥ F0, combining ≈ or < F1) is consistent across R1/VAL/R3/C2024
      and the pooled set (107 positives) narrows but does not fully separate the intervals.
- Bootstrap methodology: stratified, 1,000 resamples, seed 42, unit = NPI-year row. Legitimate.
  Two caveats to state in the paper: (i) pooled bootstrap resamples NPI-*year* rows, not
  NPI-clustered; (ii) C2024 bootstrap resamples with replacement from 23 positives, so
  percentile CIs reflect sampling noise, not model/feature uncertainty.
- The study is **not rejected** for rarity: the uncertainty is represented. It is downgraded
  to what the evidence supports — a pattern of partial, above-prevalence discrimination with
  wide intervals.

**Frozen statement:** "With 23 final-test positives, the C2024 point estimates are informative
but imprecise; the paper's external-validity claims rest on the direction and the pooled
cohort pattern, not on the C2024 point estimates alone."

---

## PART 4 — AUPRC Interpretation

- Reporting **AUPRC + prevalence + lift** is the correct scientific practice for a 0.0018%
  outcome and is exactly what the result files do. Absolute AUPRC alone would be uninterpretable;
  hiding it would be dishonest. ✓
- **Lift = AUPRC / prevalence was implemented correctly** — verified independently on the frozen
  scores for every model (e.g., M3: 5.9038e-5 / 1.7737e-5 = 3.3285 ✓). Lift CIs are computed
  per-replicate against the base prevalence, consistent with the frozen implementation.
- **Is a 3.33× lift meaningful?** Lift 3.33 (CI [1.80, 8.94]) excludes 1.0, so the ranking
  carries genuine, above-random enrichment for this proxy — but the magnitude is **weak to
  moderate and uncertain**: the CI spans "modest triage value" (≈1.8×) to "strong" (≈9×). The
  correct description is "moderate enrichment with wide uncertainty," never "strong signal."
- Operating-point check: M3 precision at 1% review ≈ 7.7e-5 vs prevalence 1.77e-5 (≈4.3×
  enrichment); at 5% ≈ 9.3e-5 (≈5.2×). Consistent with the AUPRC-based lift. ✓
- The paper must always print the absolute AUPRC next to lift. The current result tables do.

---

## PART 5 — Benchmark vs External Task (language freeze)

`PotentialFraud` and future qualifying OIG exclusion are **different outcomes**. The following
language rules are frozen:

**FORBIDDEN:**

- "Performance collapses from .95 to .71."
- "Generalization gap," "transfer performance," "the model degrades over time," or any phrasing
  implying the two numbers score the same task.

**ALLOWED (and preferred):**

- "Signal families that nearly saturate the benchmark retain only moderate discrimination for an
  independently sourced future-event proxy."
- "We compare, across **different labels**, the benchmark's discrimination with the same feature
  families' discrimination on a locked year-forward exclusion proxy."
- "Random-split benchmark AUROC did not translate into comparable ranking strength for future
  qualifying exclusions in this evaluation."

The numeric contrast is legitimate **as a contrast**: benchmark F0/F1/F2 AUROC 0.9245/0.9437/
0.9483 vs external M2/M3/M4 0.6526/0.7157/0.7055 (CIs far apart). It is never a "drop."

---

## PART 6 — Benchmark Provenance Contribution

Verdict: **B. useful reproducibility finding.**

- What is solid: schema-level consistency with CMS 2008–2010 DE-SynPUF (including the CMS
  misspelling `Osteoporasis`, 11 chronic flags, Race codes {1,2,3,5}, the 2008–2009 window);
  remapped IDs; official DE-SynPUF has **no** fraud label; the uploader's card does not state a
  label rule; Kaggle users publicly asked how labels were created. All documented with primary
  sources and access dates.
- What is not solid: no checksum-level identity against a named official SynPUF sample; the
  exact ID remap is unknown; `PotentialFraud` construction remains **UNRESOLVED**.
- No implication of malicious or fabricated labeling is warranted or allowed. The correct
  reading is an undocumented educational artifact, not a forged dataset.
- Contribution status: the provenance dossier strengthens the paper's methods section and is a
  citable resource for anyone using this benchmark — a genuine but **secondary** contribution.
  It does not by itself carry a paper.

---

## PART 7 — Outcome Versioning Contribution

Verdict: **data-validity section of the main paper** (secondary result), with the full
year-by-year table in the appendix; one sentence may appear in the abstract as a methods
finding, not as a headline.

- Measured effect: current-LEIE `EXCLDATE` filtering misses ≈1.9–16.0% of reconstructed annual
  exclusion events depending on year and match key (older years and shorter authorities worse;
  even mandatory `1128a1` loses ≈14% on a 7-year lag). Verified against
  `outcome_versioning_results.csv`.
- Novelty: **independently novel in the LEIE context** — no located publication quantifies
  current-list survivorship for OIG exclusion labels, and the Bauder/Hancock lineage labels data
  from current LEIE snapshots without this correction. However, the general phenomenon
  (survivorship/versioning bias in live-updating datasets) has precedents (e.g., MS MARCO
  survivorship-bias work; dataset-multiplicity literature). Claim it as a measured, dataset-
  specific finding — not a general discovery and not a "first" claim.
- Placement rationale: it is a measured pre-modeling result that changed the confirmatory
  labels, so it belongs in the main text's data-validity section (not limitations-only, not
  appendix-only). It remains **SECONDARY**, per the freeze. Do not use it to title the paper.

---

## PART 8 — Feature-Signal Story (frozen terminology)

Supported signal story:

- **Benchmark:** volume family 0.9245; safe non-volume 0.9437; leak-free union 0.9483; full
  (with leaks) 0.9501. Leaky extras add ≈0.0019 — leakage is real but not the performance story.
- **External proxy (C2024):** volume family 0.6526; safe non-volume 0.7157; union 0.7055.
  Pooled (107 positives): 0.6782 / 0.7275 / 0.7390.

Answers to the four questions:

1. **Is F1 > F0 notable?** Yes — the safe non-volume family ranks above the scale family on the
   benchmark **and** in every external cohort. It is a consistent directional pattern, not a
   statistically separated contrast.
2. **Does combining failing to improve externally matter?** It is not a stable effect (pooled
   M4 0.7390 slightly exceeds M3 0.7275; C2024 reverses). It shows the external task is not a
   simple additive extension of the benchmark's structure. Report; do not center.
3. **Is there robust non-volume provider signal?** Qualified yes: F1 achieves above-chance,
   above-scale ranking across all four external cohorts. Evidence of *some* utilization-signal
   beyond raw scale, for this proxy.
4. **Terminology freeze:** these are **"provider utilization, intensity, and case-mix
   aggregates"** — never "fraud signals," never "volume-only," never "the true fraud pattern."
   The volume-only narrative from before Experiment 1 is retired.

---

## PART 9 — Prior-Art Audit (fresh search, 2018–2026 + foundations)

15–20 most relevant works located/verified in this audit (relationship and novelty threat):

| # | Work (year, venue) | Dataset / problem | Relationship | Threatens novelty? |
|---|---|---|---|---|
| 1 | Bauder & Khoshgoftaar, IRI/others 2016–2020 | CMS PUF + LEIE supervised Medicare fraud | Establishes LEIE-labeling protocol; random-split; no survivorship correction | Threatens generic "LEIE classifier" claims; **not** the audit |
| 2 | Johnson & Khoshgoftaar, J. Big Data 2019 | Medicare fraud via neural nets, LEIE | Same labeling family | Partial (methods only) |
| 3 | Hancock, Bauder, Wang & Khoshgoftaar, J. Big Data 10:154 (2023) | Part B/D + LEIE, explainable, AUPRC emphasis | Closest serious baseline; current-LEIE labels; no year-forward lock | Threatens naive LEIE arms; **not** the locked future-exclusion design |
| 4 | Shekhar, Leder-Luis & Akoglu, NBER w30946 (2022) | Unsupervised explainable healthcare fraud | Unsupervised alternative | No |
| 5 | du Preez et al., Artif. Intell. Med. (2025) | Systematic review of claim-fraud ML | Documents AUC/F1 dominance, weak labels | Context; supports the audit's motivation |
| 6 | Curtis et al., J. Big Data (2025) | Review incl. Kaggle provider set | Documents continued use of the exact benchmark | Context; kills GNN-on-Kaggle as novelty |
| 7 | Yoo et al., IEEE Access (2023) | GraphSAGE on the Kaggle provider-fraud set | GNN on the same table; no volume baseline audit | Partial (same dataset) |
| 8 | Northcutt et al., NeurIPS 2021 | Pervasive label errors destabilize benchmarks | Benchmark-label-quality program | Thematic precedent; **not** this dataset |
| 9 | Arous et al., ICLR 2023 (dataset multiplicity) | Benchmark versioning | Versioning semantics | Thematic precedent for versioning section |
| 10 | "On Survivorship Bias in MS MARCO" (2022) | Survivorship in a live-updating benchmark | Closest analogue to the LEIE finding, in IR | Weakens standalone novelty of the versioning result; supports its framing |
| 11 | Guo et al., ICML 2017 | Calibration | Not used as contribution here | No |
| 12 | Elkan, IJCAI 2001 | Cost-sensitive learning | Not claimed | No |
| 13 | Geifman & El-Yaniv, NeurIPS 2017 | Selective classification | Not claimed | No |
| 14 | Mozannar & Sontag, ICML 2020 / Mao et al. 2024 | Learning to defer / workload constraints | RQ4 territory; not run | No (out of scope of completed evidence) |
| 15 | Angelopoulos & Bates 2021/2023 | Conformal prediction | Not run | No |
| 16 | medRxiv 2026.02.24 "unreliable datasets" study | Unverifiable-source health-ML datasets | Recent reliability climate; independent of this repo | Supports relevance; no overlap |
| 17 | CMS DE-SynPUF official documentation | Synthetic nature of SynPUF | Provenance anchor | Supports, doesn't threaten |
| 18 | OIG LEIE downloads page + reinstatement guidance | Current-list semantics | The direct documentary basis of the survivorship finding | Supports |

**Conclusion:** no located work performs (a) a predeclared single-column volume baseline against
the full model on the official split of this benchmark with paired bootstrap CIs, (b) a locked
year-forward evaluation against future qualifying OIG exclusions with reconstructed historical
event labels, or (c) a quantitative current-LEIE survivorship measurement. Blogs/EDA notebooks
note volume-label correlation informally; no peer-reviewed measurement exists. Gate D passes
provisionally; re-check before submission.

---

## PART 10 — Novelty Claim

Strongest defensible contribution:

> A systematic reliability audit connecting benchmark-label provenance, aggregate provider
> signal decomposition, historical outcome versioning, and locked temporal evaluation against an
> independently sourced future exclusion proxy.

**Novelty: MODERATE.** Each element has precedent somewhere (volume-EDA observations, LEIE
classifiers, benchmark-versioning literature); the **combination executed as one pre-registered,
sealed protocol with the survivorship correction is not located in the literature**. No "first"
claims are permitted; use "we systematically evaluate…".

---

## PART 11 — Paper Type

**Primary: C — benchmark / measurement paper.**
**Secondary: E — data-quality / validity paper** (provenance + outcome-versioning arms).

Not A (no new method), not B (no fraud-detection claim), not D alone (reproducibility is a
component, not the identity), not F as primary (external validity is one block of the audit).

---

## PART 12 — Claim Ledger

Full ledger with frozen exact wording: **`docs/FINAL_CLAIM_LEDGER.md`**. Summary of classes:

- PROVEN: claims 1, 3, 6, 11, 12, 14 (task-description reading), 18.
- SUPPORTED WITH LIMITATION: claims 2, 7, 8, 9, 10.
- DESCRIPTIVE ONLY: claim 9's cross-cohort ordering (as a pattern), M-model ranking on C2024.
- NOT SUPPORTED: claims 4, 5, 17.
- FORBIDDEN: claims 13, 15, 16.

---

## PART 13 — Title Audit

Current title:

> What Do Public Provider-Risk Benchmarks Actually Measure? A Reliability Audit of Label
> Provenance, Aggregate Provider Signals, and Temporal External Validity

**Verdict: KEEP.** It is accurate, non-sensational, matches the executed evidence, and does not
promise fraud detection or a "collapse" result.

Three alternatives (if a venue prefers statement titles or shorter forms):

1. "Benchmark Signal Is Not Prospective Risk: Label Provenance, Provider Aggregate Signals, and
   Locked Temporal Validation of a Public Healthcare-Fraud Benchmark"
2. "Auditing a Widely Used Provider-Risk Benchmark: Provenance, Volume and Intensity Signal
   Decomposition, and a Year-Forward Exclusion Proxy"
3. "Measuring What a Provider-Fraud Benchmark Measures" (short form, with the current subtitle
   retained)

Avoid: "misleading," "fake," "collapse," any fraud-detection implication.

---

## PART 14 — Core Figures

Minimum honest figure set:

| Figure | Content | Placement |
|---|---|---|
| Fig 1 | Provenance / label-ontology map (L5 flag vs L2 proxy vs L6 quality) | **Main** (data section) |
| Fig 2 | Exp 0 ranker vs RF + Exp 1 F0–F3 family decomposition with bootstrap CIs | **Main** (primary result) |
| Fig 3 | Within-volume (Q1–Q4 pooled) benchmark evaluation | **Appendix** (16 positives) |
| Fig 4 | Historical LEIE outcome-versioning comparison (reconstructed vs current-list, by year) | **Main** (data-validity section) |
| Fig 5 | Rolling temporal external-validation performance (R1/VAL/R3/FINAL by family) | **Main** |
| Fig 6 | Locked C2024 M0–M6 AUPRC/AUROC/lift with bootstrap uncertainty | **Main** (headline) |

No invented results; every figure is generated from frozen result JSON/CSV.

---

## PART 15 — Paper Thesis (frozen)

> On a widely used public provider-risk benchmark — whose undocumented benchmark-supplied flag is
> nearly saturated by both provider-scale and safe utilization/intensity/mix aggregates over
> CMS-synthetic-schema claims — the same aggregate signal families retain only partial, though
> above-prevalence, discrimination for an independently sourced, locked year-forward OIG
> exclusion proxy, showing that random-split benchmark AUROC is not by itself evidence of
> prospective enforcement-risk validity.

---

## PART 16 — Skeptical Review (of the study AS COMPLETED)

**Summary.** The study audits the Kaggle `PotentialFraud` provider benchmark (schema-consistent
with CMS DE-SynPUF synthetic claims; label rule unpublished), shows a single reimbursement
ranker recovers 98.87% of the official-split RF AUROC and that a safe non-volume family nearly
saturates it too, measures that current-LEIE retrospective filtering loses ≈2–16% of annual
exclusion events, and evaluates the same aggregate families against future qualifying OIG
exclusions in a locked rolling-origin design (final test: 23 positives, 0.0018% prevalence),
finding partial, above-prevalence retention (M5 AUROC 0.6825 [0.577, 0.775]; lift 3.11
[1.59, 9.20]; Gate C PARTIAL).

**Strengths.** (1) Exceptional methodological hygiene: pre-registered gates, feature/family
freezes, model-selection lock, final-test seal, source and code hashing, and an honest amendment
correcting a survivorship-biased label construction **before** any model result. (2) Correct
label semantics throughout — the benchmark flag is never called fraud, LEIE is a proxy, and the
claim-permission matrix is enforced. (3) Correct rare-event metric practice: AUPRC + prevalence +
lift. (4) The outcome-versioning measurement is genuinely useful for the PUF×LEIE literature.
(5) Full reproducibility: pinned environment, hashes, single commands; this auditor reproduced
every headline number independently.

**Major weaknesses.** (1) The flagship external-validity result rests on **23 final-test
positives**; the AUROC interval spans "weak" to "fair," and no model comparison on C2024 is
statistically separable — the paper's central external claim is a direction, not a magnitude.
(2) Pre-2025 outcome labels depend on Internet Archive captures (Grade B); residuals in both
directions for 2024 mean the event census is approximate, and left censoring before 2018 is
permanent. (3) Novelty is a bundle of individually precedented observations; the single most
citable new fact (LEIE survivorship) has an IR-benchmark analogue and is explicitly secondary.
(4) The benchmark's identity is schema-level, not checksum-level, and `PotentialFraud`
construction remains unresolved — the provenance contribution is therefore bounded.

**Minor weaknesses.** Validation-tainted C2022 metrics for the M6 family (disclosed); pooled
bootstrap units are NPI-years, not NPI-clustered; M0's pooled AUROC deviates from 0.5 by
construction (per-stage prevalence constants); "best final-test model" is a nominal label;
Stevens faculty fit rests on the audit framing rather than a methods contribution.

**Questions for authors.** (1) How would the C2024 conclusions change if one of the 23 positives
were misclassified by the Grade-B reconstruction? (2) Can you report a paired bootstrap for
M3 vs M2 on the pooled set, or explicitly retract the ranking comparison? (3) Why is the
outcome-versioning result secondary rather than a standalone data-validity note?

**Novelty:** 5/10. **Technical quality:** 7/10. **Empirical quality:** 6/10.
**Significance:** 6/10 (high relevance to a crowded, benchmark-driven subfield).
**Reproducibility:** 9/10.

**Overall recommendation: BORDERLINE** (Weak Accept at an applied/reproducibility venue if the
authors retract the un-testable model-order claims and lead with the audit, the survivorship
measurement, and the honest partial-retention pattern).

---

## PART 17 — Paperability Score

| Criterion | Score | Basis |
|---|---:|---|
| Research question | **8 / 10** | Clear, pre-registered, falsifiable; survived contact with data |
| Novelty | **5 / 10** | Moderate bundle; no "first"; versioning result partially precedented |
| Data provenance | **8 / 10** | Deeply documented; bounded by no checksum identity + unresolved label rule |
| Methodological rigor | **8 / 10** | Seals, locks, amendments-before-results; small blemish: no paired model tests |
| Statistical strength | **4 / 10** | 23 final positives; wide CIs; un-testable model ordering |
| External validity | **5 / 10** | Honest locked year-forward proxy design; Grade-B labels; left censoring; proxy ≠ fraud |
| Reproducibility | **9 / 10** | Independent full recomputation succeeded (this audit) |
| Narrative coherence | **7 / 10** | The corrected ("not just volume") story hangs together |
| Stevens outreach value | **6 / 10** | Signals rigor + measurement; not a flagship methods paper |
| **Overall paperability** | **6 / 10** | A solid applied measurement paper; not a top-venue paper |

---

## PART 18 — Should Allen Write It?

**WRITE SHORT WORKING PAPER.**

Reasoning: the evidence is fully verified and the integrity record is exemplary, so the work is
worth writing up; but novelty is moderate and statistical strength is the binding constraint, so
the investment should be **a compact, rigorously written working paper (≈6–10 pages, applied /
reproducibility / health-informatics venue)** rather than a full journal preprint. Opportunity
cost is respected: the manuscript can be assembled almost entirely from frozen artifacts plus
this ledger, in days-to-weeks, not months. A memo-only decision would waste verified, citable
results; a full preprint would over-invest relative to what 23 positives can support.

---

## PART 19 — Outreach Readiness

**SECOND PAPER.**

After a proper short manuscript is written, this project is strong enough to be a **supporting
paper** in PhD outreach — genuine evidence of measurement discipline, pre-registration, and
honest negative/partial-result reporting. It is **not** a FLAGSHIP: no new method, moderate
novelty, weak statistical strength. It is **not** DO NOT USE: the rigor and the provenance and
survivorship findings are exactly the kind of second-paper signal that differentiates a careful
student. Stevens faculty fit was not re-derived from memory; the repository's verified fit
profile (Yue Ning primary for reliability/OOD measurement; the audit framing) is consistent with
a supporting role. **Stevens outreach ready after writing: YES (as second paper).**

---

## PART 20 — No-More-Modeling Decision

**NO MORE MODELING — WRITE.**

No fatal unresolved issue remains: the only fatal issue encountered (survivor-biased outcome
labels) was found and corrected **before** modeling via a documented amendment. All gates have
been scored under frozen rules; the residual weaknesses (23 positives, Grade-B labels, left
censoring) are representable in prose and cannot be repaired by additional modeling without
violating the frozen protocol. Suggesting further experiments merely to improve the paper is
explicitly out of scope and would be outcome-driven.

---

*End of final audit. No model was trained; no experiment artifact was modified; no headline
number was taken on trust. The claim ledger (`docs/FINAL_CLAIM_LEDGER.md`) and the paper plan
(`docs/FINAL_PAPER_PLAN.md`) accompany this document.*
