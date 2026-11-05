# Final Paper Plan

**Decision:** WRITE SHORT WORKING PAPER (per `docs/FINAL_PAPER_AUDIT.md` Part 18).
**Claim ledger:** `docs/FINAL_CLAIM_LEDGER.md` (FROZEN).
**Status of evidence:** all predictive experiments complete; all headline numbers independently
reproduced; final-test integrity PASS; Gate A PASS, Gate B1 PARTIAL, Gate C PARTIAL.

---

## 1. Paper identity

- **Primary type:** benchmark / measurement paper (C).
- **Secondary type:** data-quality / validity paper (E).
- **Venue class:** applied ML / reproducibility / health-informatics (e.g., `Journal of Big
  Data`, `Patterns`-style reproducibility venues, IEEE Big Data, reproducibility workshops).
  Not a methods-track ML venue.

## 2. Title

Keep the frozen working title:

> What Do Public Provider-Risk Benchmarks Actually Measure? A Reliability Audit of Label
> Provenance, Aggregate Provider Signals, and Temporal External Validity

Alternatives (only if a venue requires): see FINAL_PAPER_AUDIT.md Part 13.

## 3. Thesis (one sentence)

> On a widely used public provider-risk benchmark — whose undocumented benchmark-supplied flag is
> nearly saturated by both provider-scale and safe utilization/intensity/mix aggregates over
> CMS-synthetic-schema claims — the same aggregate signal families retain only partial, though
> above-prevalence, discrimination for an independently sourced, locked year-forward OIG
> exclusion proxy, showing that random-split benchmark AUROC is not by itself evidence of
> prospective enforcement-risk validity.

## 4. Contributions (in order, no promotion)

1. **Measurement:** predeclared single-column and family baselines vs the full model on the
   official split, with paired bootstrap CIs (Exp 0/1).
2. **Provenance dossier:** schema-level DE-SynPUF consistency; remapped IDs; no official fraud
   label; unpublished flag rule (documented, evidence-qualified).
3. **Outcome versioning (secondary):** quantified current-LEIE survivorship omission (≈2–16% of
   annual events), corrected before modeling via Amendment 01.
4. **Locked external evaluation:** year-forward PUF × filtered-LEIE proxy, rolling-origin design,
   model-selection lock, final-test seal; PARTIAL retention with honest wide CIs.

## 5. Frozen figure set

Main: Fig 1 provenance map · Fig 2 Exp 0/1 decomposition · Fig 4 outcome versioning · Fig 5
rolling external cohorts · Fig 6 locked C2024 M0–M6 with uncertainty.
Appendix: Fig 3 within-volume evaluation.

## 6. Outline (short-paper form, ~6–10 pages)

1. Introduction — why benchmark AUROCs circulate; the audit question.
2. Benchmark provenance and label ontology (Fig 1; claim 6).
3. Protocol — pre-registered gates, splits, families, seals (1 page, refer to repo).
4. Benchmark decomposition — Exp 0/1 (Fig 2; claims 1–4, 18).
5. Outcome-versioning audit — current-LEIE survivorship (Fig 4; claims 11–12).
6. Locked temporal external evaluation — cohorts, ladder, Gate C (Figs 5–6; claims 7–10, 14).
7. Discussion — cross-label contrast language (Part 5 freeze); what the community should stop
   claiming; what remains open.
8. Limitations — 23 positives; Grade-B labels; left censoring; proxy semantics; no calibration
   block; validation-tainted C2022 for M6 family.
9. Reproducibility — hashes, seals, pinned env, commands.

## 7. Language freezes (carried into the manuscript)

- Never: "fraud detection," "LEIE ground truth," "collapse," "generalization gap," "invalid
  benchmark," "labels were volume-derived," "first."
- Always: "benchmark-supplied flag," "future qualifying OIG exclusion proxy," "utilization,
  intensity, and case-mix aggregates," AUPRC + prevalence + lift together.

## 8. What is explicitly OUT of the paper

LLM/GenAI layer · CMS nursing-home pipeline · cost/selective-prediction machinery (RQ4) ·
synthetic feedback loop · any claim not in the frozen ledger · any new model family.

## 9. Effort and sequencing

- Week 1: assemble figures from frozen JSON/CSV (no re-runs); draft §2–§4.
- Week 2: draft §5–§7 and the limitation section; hostile-review pass against
  `FINAL_PAPER_AUDIT.md` Part 16.
- Week 3: reproducibility appendix; one-pass polish; arXiv/working-paper deposit.
- Optional, only after deposit: pre-submission Gate D re-check of prior art.

## 10. Outreach positioning

- Role: SECOND PAPER in PhD outreach (supporting evidence of rigor, pre-registration, and
  honest reporting). Not the flagship.
- Fit line: reliability/measurement framing matches Yue Ning's OOD/measurement interests;
  present the audit as evidence of evaluation discipline, not as a fraud-detector.
- Do not email faculty with this as the lead project; use it to demonstrate what the student
  does when a result is uncomfortable.

## 11. Non-negotiables (do not reverse in the writing phase)

- Gate C stays PARTIAL; no rhetoric converts it.
- `PotentialFraud` construction stays UNRESOLVED.
- No new experiments of any kind before the working paper is deposited.
- All tables generated from `research/experiment_*` result files; no hand-edited numbers.

*End of paper plan.*
