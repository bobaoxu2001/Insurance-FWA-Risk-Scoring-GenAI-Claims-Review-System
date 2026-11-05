# Experiment 1 — Frozen Result

**Status:** COMPLETE
**Experiment 0 Gate A:** PASS
**Gate B1:** PARTIAL
**Label Construction Gate:** UNRESOLVED

**F0 AUROC:** 0.9245
**F1 AUROC:** 0.9437
**F2 AUROC:** 0.9483
**F3 AUROC:** 0.9501

**F0 Recovery:** 0.9730 (97.30%)
**F1 Recovery:** 0.9933 (99.33%)
**F2 Recovery:** 0.9980 (99.80%)

**F3 − F0:** 0.0257
**F3 − F1:** 0.0064
**F3 − F2:** 0.0019

**F2 − F0 Incremental Safe Signal:** 0.0238 (paired 95% CI [0.0122, 0.0373])

**Within-volume powered?:** YES
**Within-volume F3 AUROC:** 0.8369 (Q1–Q4 pooled; 16 positives / 871 test rows)
**Within-volume drop:** 0.1133

**H1A:** PASS
**H1B:** FAIL
**H1C:** FAIL
**H1D:** PASS

**Primary conclusion:** The 13-feature volume family recovers 97.3% of current-benchmark AUROC, but the 12-feature safe non-volume set recovers 99.3% and is only 0.0064 AUROC below F3. Leaky extras add almost nothing (F3 − F2 = 0.0019). Ranking weakens outside the top reimbursement quintile (drop 0.113). Volume is a major contributor; it is not the only remaining benchmark signal. `PotentialFraud` construction remains unpublished.

---

## 1. Source integrity

| Object | SHA-256 after run | Match pre-run? |
|---|---|---|
| `data/processed/provider_modeling_table.csv` | `302c9bad44399391fee3058cb307ff6a8d766b0440ea1f8bf68b96d84ea887dd` | yes |
| `research/experiment_0/results/experiment_0_results.json` | `3ad8c8e2e00eb5ef81b958ecfb1eab3d1c2b0a169c3c993aceb00b516b493e48` | yes |
| `research/experiment_0/run_experiment_0.py` | `d771e9e55f4626b510a605183388bf76770996e5362da90800d0aacdf4620a7f` | yes |
| `docs/EXPERIMENT_1_SCOPE.md` | `ddbce705610c75ca1027f0eaf699b2905fd611e9cc971b88e6a7e952d8769a21` | yes |
| `docs/EXPERIMENT_1_PROTOCOL.yaml` | `19d6fac40e568d33bb2c274bd6fa8e7dd5185994c4eed0d1f6c802bfd37a8110` | yes |
| `docs/RELIABILITY_AUDIT_RESEARCH_PROTOCOL.md` | `4114baf270322190707c68476d04596bf890ab8a7c560a73a35d10599252274b` | yes |
| `src/modeling.py` | `aeed886d11e22aac3d16d10e50336d432d9886af5e1337a4fdefff450b29136b` | yes |

No production source, README, or Experiment 0 artifact was modified. No LEIE files were acquired.

---

## 2. Protocol integrity

Markdown and YAML agreed on feature lists, split, RF spec, AUROC primary / AUPRC secondary, H1A–H1C thresholds, and Gate B1 precedence. No `EXPERIMENT_1_PROTOCOL_CONFLICT`.

H1D underpowered label: YAML/scope say `INCONCLUSIVE`; this run was **powered**, so that naming difference was unused.

---

## 3. Feature-set manifest

Integrity asserts passed before any fit: F0∩F1=∅, F2=F0∪F1, counts 13/12/25/32.

| Set | n | SHA-256 of ordered JSON list |
|---|---:|---|
| F0 | 13 | `bd04787731f9665fa7d0f8c07b6c0577041c5c93fae86845644ed140d695d3c3` |
| F1 | 12 | `3256b2ef810ccffa09d774b1f9145389d3951fb9865115db46976b5451f2fee5` |
| F2 | 25 | `ac30283e29d2a15c59ab35b363e3f33e336a59d4a7c9c65d6c0aa9a47fa510e7` |
| F3 | 32 | `d4a8d5a5e94f07df05b18d79558e43296da78e13f229b7ea8cabd1b531f4feeb` |

Columns were not edited after seeing results.

---

## 4. Benchmark-control reproduction

- Split reconstructed: test Provider SHA-256 `fd4c069686ea05cdf6ec70bdd49c4c42966aa4c12721dfa735f6aa4728abcc30` (matches Experiment 0).
- Train/test: 4328 / 1082; test positives 101.
- **F3_CONTROL_AUROC = 0.9501367567949454**
- Experiment 0 RF AUROC = 0.9501
- |diff| = 0.000037 < 0.010 abort tolerance.

**F3 control reproduced.**

---

## 5. Experiment 1A results

Same RF hyperparameters on each frozen family. No tuning.

| Set | Features | AUROC | AUPRC | Recovery vs F3 |
|---|---:|---:|---:|---:|
| F0 volume | 13 | 0.9245 | 0.6556 | 97.30% |
| F1 non-volume safe | 12 | 0.9437 | 0.7157 | 99.33% |
| F2 leak-free (F0∪F1) | 25 | 0.9483 | 0.7068 | 99.80% |
| F3 current benchmark | 32 | 0.9501 | 0.7396 | 100% |
| Exp 0 `total_reimbursed` ranker (reference only) | 1 | 0.9394 | — | 98.87% of Exp 0 RF |

H1A (volume family recovers F3): recovery 0.973 ≥ 0.95 **and** Δ 0.0257 ≤ 0.030 → **PASS**.

H1B (F1 at least 0.050 worse than F3): Δ = 0.0064 < 0.050 → **FAIL**.

H1C (F3 − F2 ≥ 0.020): Δ = 0.0019 < 0.020 → **FAIL**.

FA (F1 itself recovers F3): recovery 0.993 ≥ 0.95 → **true**.

Descriptive F1 − F0 = +0.0192 AUROC (not a frozen hypothesis).

---

## 6. Paired uncertainty

1,000 stratified paired bootstraps of the fixed test rows, seed 42.

| Quantity | Point | 95% CI |
|---|---:|---|
| F0 AUROC | 0.9245 | [0.8936, 0.9521] |
| F1 AUROC | 0.9437 | [0.9132, 0.9698] |
| F2 AUROC | 0.9483 | [0.9200, 0.9724] |
| F3 AUROC | 0.9501 | [0.9243, 0.9732] |
| F3 − F0 | 0.0257 | [0.0135, 0.0396] |
| F3 − F1 | 0.0064 | [−0.0045, 0.0190] |
| F3 − F2 | 0.0019 | [−0.0014, 0.0058] |
| F2 − F0 | 0.0238 | [0.0122, 0.0373] |

CIs were **not** used to rewrite H1A–H1C point-estimate decisions.

---

## 7. Experiment 1B results

Train-only `total_reimbursed` quintile edges applied to test.

| Quintile | Top? | N | Pos | Prev | Per-stratum F3 AUROC |
|---|---|---:|---:|---:|---|
| 0 | no | 226 | 0 | 0.000 | UNDERPOWERED |
| 1 | no | 217 | 1 | 0.005 | UNDERPOWERED |
| 2 | no | 231 | 3 | 0.013 | UNDERPOWERED |
| 3 | no | 197 | 12 | 0.061 | UNDERPOWERED |
| 4 | **yes** | 211 | 85 | 0.403 | 0.8782 (reportable) |

Primary pool (test excluding top quintile): N = 871, positives = **16** ≥ 15 → **POWERED**.

- AUROC_F3_NON_TOP = **0.8369**
- AUPRC_F3_NON_TOP = 0.2659
- WithinVolumeDrop = 0.9501 − 0.8369 = **0.1133** ≥ 0.10 → **H1D PASS**

Note: 16 positives is the protocol minimum. Individual Q0–Q3 strata are underpowered; only the frozen **pooled** Q1–Q4 contrast is used for H1D.

---

## 8. Experiment 1C results

- IncrementalSafeSignal = AUROC(F2) − AUROC(F0) = **0.0238**
- Paired 95% CI [0.0122, 0.0373] excludes 0
- Frozen H1E (Δ ≥ 0.020 **and** CI excludes 0) → **PASS**

Safe non-volume features add a small ranking increment beyond the volume family. This is not a causal claim.

---

## 9. Gate B1 evaluation

YAML/scope rule:

- PASS = H1A and H1B
- PARTIAL = H1A and not H1B
- FAIL = FA and (H1D inconclusive or FB)

Observed: H1A **PASS**, H1B **FAIL** → **GATE_B1 = PARTIAL**.

FAIL does not trigger: H1D is PASS (drop 0.113, not FB).

---

## 10. Permitted interpretation

> Provider scale is a major contributor to benchmark discrimination under the official split (F0 recovers 97.3% of F3 AUROC), although meaningful non-volume signal remains (F1 AUROC 0.9437, only 0.0064 below F3). Ranking is weaker outside the top reimbursement quintile. Full-table/full-graph extras add almost no AUROC (F3 − F2 = 0.0019).

---

## 11. Forbidden interpretation

- Not allowed: “Fraud labels were generated from reimbursement.”
- Not allowed: “Real-world fraud is just provider volume.”
- Not allowed: “All Medicare fraud papers using this benchmark are invalid.”
- Not allowed: “Safe non-volume features are useless” (F1 is strong; H1E holds).
- Not allowed: treating F3 − F0 as valid incremental clinical signal (F3 includes leaky columns).

**LABEL_CONSTRUCTION_GATE remains UNRESOLVED.** Model results did not change it.

---

## 12. Remaining uncertainty

- `PotentialFraud` still has no published construction rule.
- F1’s strength may reflect intensity/mix that is *statistically tied* to volume without being volume **totals**; Experiment 1 does not residualize those features (residualization was appendix-only and was not run).
- Within-volume H1D uses only 16 positives; the point estimate meets the 0.10 drop rule but is imprecise.
- Dataset is still not checksum-matched to a named official DE-SynPUF sample.

---

## 13. Files created

```
research/experiment_1/README.md
research/experiment_1/run_experiment_1.py
research/experiment_1/feature_sets.py
research/experiment_1/config/experiment_1.yaml
research/experiment_1/tests/test_experiment_1.py
research/experiment_1/results/experiment_1_results.json
research/experiment_1/results/feature_family_results.csv
research/experiment_1/results/bootstrap_results.json
research/experiment_1/results/within_volume_results.csv
research/experiment_1/manifests/data_manifest.json
research/experiment_1/manifests/run_manifest.json
research/experiment_1/manifests/feature_set_manifest.json
docs/EXPERIMENT_1_RESULT.md
```

---

## 14. Reproducibility command

From repository root (after Experiment 0 venv exists):

```bash
research/experiment_0/.venv/bin/python -m pytest -q research/experiment_1/tests
research/experiment_0/.venv/bin/python research/experiment_1/run_experiment_1.py
```

Eight unit tests passed before interpretation. Environment: CPython 3.12.13, sklearn 1.9.0, pandas 3.0.5, numpy 1.26.4.

---

## 15. Git state after run

- Branch: `master`
- HEAD: `c96da72445e126ff714b973cd16455b00de6de10`
- Untracked: `docs/`, `research/`
- No diffs to `src/`, `data/`, README, Experiment 0 runner/results, or frozen Experiment 1 scope/YAML
- LEIE not started; no later experiment run

---

*End of Experiment 1 record.*
