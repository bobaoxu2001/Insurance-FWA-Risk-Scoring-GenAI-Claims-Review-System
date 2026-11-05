# Final Claim Ledger — Frozen

**Status: FROZEN.**
**Authority:** `docs/FINAL_PAPER_AUDIT.md` (Part 12) and the independent recomputation recorded
therein. Every number behind these claims was independently recomputed from frozen artifacts.
No claim may be upgraded after this freeze without a new documented experiment.

Classes: **PROVEN** (verified, precise wording required) · **SUPPORTED WITH LIMITATION**
(evidence real, wording must carry the caveat) · **DESCRIPTIVE ONLY** (observed pattern, no
inferential force) · **NOT SUPPORTED** (evidence insufficient or contradicts) · **FORBIDDEN**
(may not appear in any manuscript or outreach text).

---

## 1. A single reimbursement variable recovers nearly all benchmark AUROC.
**Class: PROVEN.**
Exact wording: "On the official 80/20 seed-42 split of the benchmark's provider table, a raw
`total_reimbursed` ranking recovers 98.87% of the reproduced Random Forest test AUROC
(0.9394 vs 0.9501; paired-bootstrap 95% CI for the difference [−0.0049, 0.0273])."

## 2. Provider-scale features dominate the benchmark.
**Class: SUPPORTED WITH LIMITATION.**
Exact wording: "The 13-feature provider-scale family recovers 97.3% of the full benchmark's
official-split AUROC, and discrimination weakens materially when the top reimbursement quintile
is excluded (0.8369 within Q1–Q4, a 0.113 drop). Scale is a major driver, but it is not the only
one."

## 3. Safe non-volume features also nearly saturate the benchmark.
**Class: PROVEN.**
Exact wording: "A 12-feature family of safe utilization, intensity, and case-mix aggregates
achieves 0.9437 AUROC — 99.33% of the full model — on the same split."

## 4. Leak-prone features materially inflate benchmark performance.
**Class: NOT SUPPORTED.**
The leaky full-table/full-graph features add 0.0019 AUROC (F3 − F2), below the frozen 0.020
materiality threshold (H1C FAIL). The leakage is real and documented, but it is not the
performance story. Allowed instead: "Leaky extras contribute little AUROC on this benchmark
under this split; their removal (F2) barely changes performance."

## 5. PotentialFraud labels were constructed from reimbursement.
**Class: NOT SUPPORTED** (hypothesis only; LABEL_CONSTRUCTION_GATE = UNRESOLVED).
Allowed instead: "The flag's construction rule is unpublished; the flag correlates strongly
with reimbursement and with safe aggregate features, but the construction mechanism is
unknown."

## 6. PotentialFraud provenance is insufficiently documented.
**Class: PROVEN.**
Exact wording: "The benchmark-supplied `PotentialFraud` flag has no published construction
rule in the dataset card or any located official source; Kaggle users publicly asked how the
labels were created, and the dataset card does not answer."

## 7. Aggregate provider signals transfer poorly to future LEIE exclusions.
**Class: SUPPORTED WITH LIMITATION.**
Exact wording (different-label, not a generalization claim): "Signal families that nearly
saturate the benchmark retain only partial discrimination for an independently sourced future
qualifying OIG exclusion proxy (frozen RF AUROC 0.6825, 95% CI [0.577, 0.775], vs 0.9501 on the
benchmark). The two targets are different estimands; this is a cross-label contrast, not a
performance drop."

## 8. Aggregate provider signals retain moderate future-exclusion discrimination.
**Class: SUPPORTED WITH LIMITATION.**
Exact wording: "On the locked C2024 test (23 positives, prevalence 0.0018%), the fitted
families rank above chance (AUROC CIs exclude 0.50; lift 3.11, 95% CI [1.59, 9.20] for the
frozen RF), consistent with partial retention; the magnitude is uncertain because of the
23-positive sample."

## 9. Safe non-volume signals outperform volume on the locked C2024 proxy task.
**Class: SUPPORTED WITH LIMITATION** (as a directional pattern).
Exact wording: "Safe non-volume point estimates exceed the provider-scale family in all four
external cohorts (C2024: 0.7157 vs 0.6526 AUROC; pooled: 0.7275 vs 0.6782), a consistent
directional pattern; the intervals overlap and no paired test separates the families, so this
is not claimed as a significant difference."

## 10. Benchmark AUROC exaggerates real-world performance.
**Class: SUPPORTED WITH LIMITATION.**
Exact wording: "Random-split benchmark AUROC substantially exceeds the ranking strength the
same feature families achieve for a future exclusion proxy in this evaluation. 'Real-world
performance' is not claimed: the proxy is an administrative enforcement outcome, not fraud
incidence."

## 11. Current LEIE retrospective filtering introduces historical label survivorship bias.
**Class: PROVEN.**
Exact wording: "Filtering a current LEIE snapshot by `EXCLDATE` reconstructs only surviving
exclusions; compared with reconstructed monthly exclusion-event files, approximately 2–16% of
annual events are missing, depending on year and match key, with older years and shorter
authorities most affected."

## 12. Historical label versioning changes annual positive counts.
**Class: PROVEN.**
Exact wording: "Replacing the survivor-biased construction with monthly-event reconstruction
changed the PUF-linked PRIMARY positive counts from 31/19/14/21/31/27/22 to
34/23/14/24/31/29/23 across cohorts 2018–2024 (final test: 22 → 23)."

## 13. The study detects insurance fraud.
**Class: FORBIDDEN.**

## 14. The study predicts future HHS-OIG exclusions.
**Class: PROVEN** (task-description reading only).
Exact wording: "The study predicts new qualifying OIG exclusions of pre-specified
program-integrity types (`1128a1`, `1128a3`, `1128b1`, `1128b7`, `1128aa`) with
`EXCLDATE` in year t+1 among year-t Medicare Part B billing NPIs with no observed prior
exclusion. It does not claim to predict fraud."

## 15. LEIE is fraud ground truth.
**Class: FORBIDDEN.** LEIE is an enforcement-visible proxy; reinstatements and non-fraud
exclusion types preclude ground-truth status.

## 16. The benchmark is invalid.
**Class: FORBIDDEN.** The supported reading is: the benchmark has undocumented labels, strong
volume/aggregate dependence, and no demonstrated prospective validity — use it only with
disclosed limitations.

## 17. The benchmark should not be used.
**Class: NOT SUPPORTED.** The evidence supports "use with disclosed limitations for
benchmark-flag and reproducibility studies," not prohibition.

## 18. Random-split benchmark discrimination is insufficient evidence of temporal external
## validity.
**Class: PROVEN** (for this benchmark–proxy pair).
Exact wording: "Strong random-split discrimination on this benchmark coexists with only partial
discrimination for a future exclusion proxy, demonstrating that benchmark AUROC is not, by
itself, evidence of prospective validity."

---

## Additional frozen statements

- **Benchmark–external language (Part 5):** allowed only the cross-label contrast wording;
  "collapse/generalization gap" language is FORBIDDEN.
- **Terminology (Part 8):** features are "utilization, intensity, and case-mix aggregates,"
  never "fraud signals"; the outcome is "future qualifying OIG exclusion," never "fraud."
- **Model ordering:** "best final-test model (M3)" is a nominal point-estimate label, not a
  tested superiority claim (DESCRIPTIVE ONLY).
- **Prevalence discipline (Part 4):** AUPRC must always be printed with prevalence and lift.

*This ledger is frozen. No claim may move to a stronger class without a new documented
experiment; wording edits may only add caveats, never remove them.*
