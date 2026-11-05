# Experiment 2 — Temporal External-Validity Result

**Status:** COMPLETE
**Gate A:** PASS
**Gate B1:** PARTIAL
**Gate C0:** C0_PASS_MULTIYEAR
**Amendment 01:** ADOPTED
**Old survivor labels:** SUPERSEDED
**Gate C:** PARTIAL

**External outcome:** new qualifying OIG exclusion in calendar year *t*+1 (PRIMARY reason codes)
**LEIE role:** PROXY
**Final test:** C2024 — 2024 → 2025
**Final-test N:** 1,296,703
**Final-test positives:** 23
**Final-test prevalence:** 0.0018%

**Primary metric:** AUPRC

**Best final-test AUPRC:** M3 0.000059
**Best final-test lift:** M3 3.33
**Best final-test AUROC:** M3 0.7157

**Frozen RF final-test AUPRC:** 0.000055
**Frozen RF final-test lift:** 3.11
**Frozen RF final-test AUROC:** 0.6825
**Frozen RF AUROC 95% CI:** [0.5767, 0.7755]
**Frozen RF lift 95% CI:** [1.59, 9.20]

**Pooled OOT positives:** 107
**Pooled OOT RF AUPRC:** 0.000063
**Pooled OOT RF lift:** 2.93
**Pooled OOT RF AUROC:** 0.6679

**Final-test integrity:** PASS

**Primary conclusion:** Benchmark-scale discrimination does not carry over at comparable strength to the future-exclusion proxy, although some aggregate provider signal persists.

---

## 1. Provenance and protocol integrity

- Original `docs/EXPERIMENT_2_SCOPE.md` and `docs/EXPERIMENT_2_PROTOCOL.yaml` were not overwritten.
- Amendment 01 is ADOPTED. Binding labels are monthly exclusion-event reconstructions.
- Final pre-run freeze: `docs/EXPERIMENT_2_PRE_RUN_FREEZE.md`.
- Experiments 0 and 1 result files were not modified.
- Feature-dictionary SHA-256: `8294c7ed7e3c6cd39bfcdcae7ab9974599da0b6e27cdfc5369e535378e72c00c`.
- Model-selection lock SHA-256: `7ea216ed368c3ed560bb59ecbca8afbc15bb4925385432a3e3db0bce046d9b5f`.
- `FINAL_TEST_OPENED_AT`: 2026-08-16T09:13:50Z.
- C2024 was not used in model selection: `False`.
- Environment: CPython / sklearn from `research/experiment_0/.venv` (sklearn 1.9.0).

## 2. Amendment 01 label reconstruction

Survivor-biased current-LEIE `EXCLDATE` filtering was not used as the event census.

Binding Option-2 PRIMARY positives: C2018=34, C2019=23, C2020=14, C2021=24, C2022=31, C2023=29, C2024=23.

Washout: observed-history permanent ineligibility. Left censoring: no observed prior ≠ never excluded.

## 3. Cohort characteristics

| Cohort | Feature → outcome | Eligible N | Pos | Prevalence | Grade | Role |
|---|---|---:|---:|---:|---|---|
| C2018 | 2018 → 2019 | 1,121,436 | 34 | 0.00303% | B | train origin |
| C2019 | 2019 → 2020 | 1,155,848 | 23 | 0.00199% | B | train / inner val |
| C2020 | 2020 → 2021 | 1,161,520 | 14 | 0.00121% | B | robustness only |
| C2021 | 2021 → 2022 | 1,198,736 | 24 | 0.00200% | B | rolling OOT |
| C2022 | 2022 → 2023 | 1,230,264 | 31 | 0.00252% | B | validation |
| C2023 | 2023 → 2024 | 1,259,317 | 29 | 0.00230% | B | rolling OOT |
| C2024 | 2024 → 2025 | 1,296,703 | 23 | 0.00177% | A+B | final test |

## 4. Model definitions

M0 prevalence; M1 raw `Tot_Mdcr_Pymt_Amt`; M2/M3/M4/M6 L2 logistic on F0/F1/F2/F2 with C ∈ {0.01, 0.1, 1, 10}; M5 RF n_estimators=200, max_depth=12, class_weight=balanced, random_state=42.

Selected C (R1, on C2019): {"M2": 10.0, "M3": 0.01, "M4": 10.0, "M6": 10.0}.
Selected C (VALIDATION, locked for R3/FINAL): {"M2": 10.0, "M3": 0.01, "M4": 0.1, "M6": 0.1}.

## 5. Rolling-origin training design

| Stage | Fit years | Score | Role |
|---|---|---|---|
| R1 | 2018 | 2021 | rolling OOT; C from C2019 |
| VALIDATION | 2018, 2019, 2021 | 2022 | validation; C locked here |
| R3 | 2018, 2019, 2021, 2022 | 2023 | rolling OOT; C locked |
| FINAL | 2018, 2019, 2021, 2022, 2023 | 2024 | locked final test |

No random split. C2020 excluded from the primary path.

## 6. Rolling OOT results

| Model | Stage | Feature family | N | Positives | Prevalence | AUPRC | AUPRC 95% CI | Lift | Lift 95% CI | AUROC | AUROC 95% CI |
|---|---|---|---:|---:|---:|---:|---|---:|---|---:|---|
| M0 | R1 | none (prevalence) | 1,198,736 | 24 | 0.0020% | 0.000020 | [0.000020, 0.000020] | 1.00 | [1.00, 1.00] | 0.5000 | [0.5000, 0.5000] |
| M1 | R1 | Tot_Mdcr_Pymt_Amt | 1,198,736 | 24 | 0.0020% | 0.000026 | [0.000016, 0.000066] | 1.28 | [0.79, 3.31] | 0.4230 | [0.2830, 0.5670] |
| M2 | R1 | F0 volume | 1,198,736 | 24 | 0.0020% | 0.000102 | [0.000035, 0.000489] | 5.11 | [1.75, 24.42] | 0.6970 | [0.5787, 0.8063] |
| M3 | R1 | F1 safe non-volume | 1,198,736 | 24 | 0.0020% | 0.000043 | [0.000029, 0.000087] | 2.14 | [1.45, 4.35] | 0.6700 | [0.5722, 0.7657] |
| M4 | R1 | F2 = F0 ∪ F1 | 1,198,736 | 24 | 0.0020% | 0.000076 | [0.000042, 0.000242] | 3.77 | [2.10, 12.08] | 0.7681 | [0.6767, 0.8475] |
| M5 | R1 | F2 = F0 ∪ F1 | 1,198,736 | 24 | 0.0020% | 0.000651 | [0.000021, 0.006170] | 32.52 | [1.06, 308.15] | 0.5880 | [0.5011, 0.6792] |
| M6 | R1 | F2 = F0 ∪ F1 | 1,198,736 | 24 | 0.0020% | 0.000076 | [0.000042, 0.000242] | 3.77 | [2.10, 12.08] | 0.7681 | [0.6767, 0.8475] |
| M0 | VALIDATION | none (prevalence) | 1,230,264 | 31 | 0.0025% | 0.000025 | [0.000025, 0.000025] | 1.00 | [1.00, 1.00] | 0.5000 | [0.5000, 0.5000] |
| M1 | VALIDATION | Tot_Mdcr_Pymt_Amt | 1,230,264 | 31 | 0.0025% | 0.000044 | [0.000023, 0.000123] | 1.76 | [0.90, 4.88] | 0.4601 | [0.3466, 0.5703] |
| M2 | VALIDATION | F0 volume | 1,230,264 | 31 | 0.0025% | 0.000090 | [0.000054, 0.000252] | 3.58 | [2.16, 9.99] | 0.7585 | [0.6696, 0.8354] |
| M3 | VALIDATION | F1 safe non-volume | 1,230,264 | 31 | 0.0025% | 0.000103 | [0.000065, 0.000197] | 4.08 | [2.57, 7.80] | 0.7586 | [0.6648, 0.8503] |
| M4 | VALIDATION | F2 = F0 ∪ F1 | 1,230,264 | 31 | 0.0025% | 0.000124 | [0.000068, 0.000382] | 4.93 | [2.70, 15.18] | 0.7805 | [0.7049, 0.8517] |
| M5 | VALIDATION | F2 = F0 ∪ F1 | 1,230,264 | 31 | 0.0025% | 0.000172 | [0.000050, 0.000965] | 6.84 | [1.97, 38.31] | 0.7051 | [0.6195, 0.7877] |
| M6 | VALIDATION | F2 = F0 ∪ F1 | 1,230,264 | 31 | 0.0025% | 0.000124 | [0.000068, 0.000382] | 4.93 | [2.70, 15.18] | 0.7805 | [0.7049, 0.8517] |
| M0 | R3 | none (prevalence) | 1,259,317 | 29 | 0.0023% | 0.000023 | [0.000023, 0.000023] | 1.00 | [1.00, 1.00] | 0.5000 | [0.5000, 0.5000] |
| M1 | R3 | Tot_Mdcr_Pymt_Amt | 1,259,317 | 29 | 0.0023% | 0.000030 | [0.000020, 0.000069] | 1.29 | [0.86, 2.98] | 0.4812 | [0.3745, 0.5956] |
| M2 | R3 | F0 volume | 1,259,317 | 29 | 0.0023% | 0.000033 | [0.000025, 0.000053] | 1.43 | [1.08, 2.29] | 0.5969 | [0.4821, 0.7015] |
| M3 | R3 | F1 safe non-volume | 1,259,317 | 29 | 0.0023% | 0.000097 | [0.000045, 0.000418] | 4.23 | [1.97, 18.17] | 0.7496 | [0.6690, 0.8187] |
| M4 | R3 | F2 = F0 ∪ F1 | 1,259,317 | 29 | 0.0023% | 0.000054 | [0.000035, 0.000163] | 2.36 | [1.51, 7.08] | 0.6974 | [0.6041, 0.7799] |
| M5 | R3 | F2 = F0 ∪ F1 | 1,259,317 | 29 | 0.0023% | 0.000061 | [0.000038, 0.000152] | 2.66 | [1.67, 6.62] | 0.7223 | [0.6501, 0.7923] |
| M6 | R3 | F2 = F0 ∪ F1 | 1,259,317 | 29 | 0.0023% | 0.000054 | [0.000035, 0.000163] | 2.36 | [1.51, 7.08] | 0.6974 | [0.6041, 0.7799] |

C2021 and C2023 are confirmatory rolling checks. C2022 is validation (M6-family C was selected on this year).

## 7. Pooled OOT results

Concatenated rolling-origin scores for C2021+C2022+C2023+C2024 (not a random pool; not a macro-average).

| Model | Feature family | N | Positives | Prevalence | AUPRC | AUPRC 95% CI | Lift | Lift 95% CI | AUROC | AUROC 95% CI |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---|
| M0 | none (prevalence) | 4,985,020 | 107 | 0.0021% | 0.000021 | [0.000019, 0.000024] | 0.97 | [0.88, 1.11] | 0.4857 | [0.4338, 0.5377] |
| M1 | Tot_Mdcr_Pymt_Amt | 4,985,020 | 107 | 0.0021% | 0.000024 | [0.000019, 0.000037] | 1.12 | [0.88, 1.71] | 0.4551 | [0.3960, 0.5138] |
| M2 | F0 volume | 4,985,020 | 107 | 0.0021% | 0.000046 | [0.000037, 0.000072] | 2.16 | [1.72, 3.37] | 0.6782 | [0.6263, 0.7294] |
| M3 | F1 safe non-volume | 4,985,020 | 107 | 0.0021% | 0.000063 | [0.000047, 0.000100] | 2.92 | [2.19, 4.67] | 0.7275 | [0.6838, 0.7761] |
| M4 | F2 = F0 ∪ F1 | 4,985,020 | 107 | 0.0021% | 0.000062 | [0.000048, 0.000097] | 2.89 | [2.22, 4.50] | 0.7390 | [0.6963, 0.7817] |
| M5 | F2 = F0 ∪ F1 | 4,985,020 | 107 | 0.0021% | 0.000063 | [0.000038, 0.000154] | 2.93 | [1.77, 7.17] | 0.6679 | [0.6191, 0.7110] |
| M6 | F2 = F0 ∪ F1 | 4,985,020 | 107 | 0.0021% | 0.000062 | [0.000048, 0.000097] | 2.89 | [2.22, 4.50] | 0.7390 | [0.6963, 0.7817] |

## 8. Locked C2024 final-test results

Seal opened at 2026-08-16T09:13:50Z. No post-test retune.

| Model | Feature family | N | Positives | Prevalence | AUPRC | AUPRC 95% CI | Lift | Lift 95% CI | AUROC | AUROC 95% CI |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---|
| M0 | none (prevalence) | 1,296,703 | 23 | 0.0018% | 0.000018 | [0.000018, 0.000018] | 1.00 | [1.00, 1.00] | 0.5000 | [0.5000, 0.5000] |
| M1 | Tot_Mdcr_Pymt_Amt | 1,296,703 | 23 | 0.0018% | 0.000016 | [0.000014, 0.000025] | 0.93 | [0.76, 1.42] | 0.4527 | [0.3339, 0.5630] |
| M2 | F0 volume | 1,296,703 | 23 | 0.0018% | 0.000030 | [0.000022, 0.000048] | 1.66 | [1.23, 2.71] | 0.6526 | [0.5344, 0.7497] |
| M3 | F1 safe non-volume | 1,296,703 | 23 | 0.0018% | 0.000059 | [0.000032, 0.000159] | 3.33 | [1.80, 8.94] | 0.7157 | [0.6180, 0.8160] |
| M4 | F2 = F0 ∪ F1 | 1,296,703 | 23 | 0.0018% | 0.000053 | [0.000031, 0.000129] | 2.98 | [1.77, 7.29] | 0.7055 | [0.5943, 0.8077] |
| M5 | F2 = F0 ∪ F1 | 1,296,703 | 23 | 0.0018% | 0.000055 | [0.000028, 0.000163] | 3.11 | [1.59, 9.20] | 0.6825 | [0.5767, 0.7755] |
| M6 | F2 = F0 ∪ F1 | 1,296,703 | 23 | 0.0018% | 0.000053 | [0.000031, 0.000129] | 2.98 | [1.77, 7.29] | 0.7055 | [0.5943, 0.8077] |

## 9. M0–M6 comparison

Best final-test AUPRC is **M3**. Frozen RF (M5) final-test AUROC is 0.6825 with lift 3.11.

## 10. F0 / F1 / F2 external comparison

Final-test AUROC: M2 (F0) 0.6526; M3 (F1) 0.7157; M4 (F2) 0.7055.

Safe non-volume (F1) ranks above provider-scale (F0) on the final test; combining them does not restore a volume-dominated ranking. Frozen H2-VOL=not supported; H2-SAFE=not supported; H2-INC=supported.

This is a different label from Experiment 1. Ranking resemblance is descriptive only.

## 11. Gate C calculation

C2024 M5 AUROC \(A_E\) = 0.6825, 95% CI [0.5767, 0.7755].
C2024 M5 AUPRC lift \(L_E\) = 3.11, 95% CI [1.59, 9.20].
C2024 retention class: PARTIAL.
Pooled OOT M5 AUROC = 0.6679, lift = 2.93, class PARTIAL.
C2024 positives = 23 (≥20). Pooled positives = 107 (≥50).
AUROC CI span of both <0.65 and ≥0.80: False.

**Gate C = PARTIAL** (internal code `PARTIAL`). Basis: C2024_M5_with_pooled_companion.

## 12. Benchmark-vs-external interpretation

Experiment 1 F0/F1/F2 AUROCs were 0.9245 / 0.9437 / 0.9483 on the undocumented PotentialFraud flag. The LEIE target is a different estimand. Lower external AUROC is not a paired generalization gap on the same task.

> We test whether the aggregate provider signals that nearly saturate the undocumented PotentialFraud benchmark retain discrimination for an independently sourced future-exclusion proxy task.

## 13. Outcome-versioning secondary finding

Current-LEIE retrospective `EXCLDATE` filtering misses a non-trivial share of reconstructed monthly exclusion events (audit: about 2–16% depending on year). This is a pre-modeling measurement. Status: **SECONDARY**. See `research/experiment_2/results/outcome_versioning_results.csv`.

## 14. Sensitivity analyses

C2020-added final-test training was predeclared. It does **not** replace Gate C or the primary C2024 table. Results (if present) are in `research/experiment_2/results/sensitivity_c2020_final_test.csv` and are labeled SENSITIVITY.

No unregistered sensitivities were run. Reason-code expansions were not executed in this run.

## 15. Limitations

- LEIE NPI missingness ~89.7%; most exclusions never enter the Part B rendering PUF.
- Pre-2018 exclusion/reinstatement history is left-censored.
- 2018–2024 official-domain REIN files were not ingested.
- PUF files are R25/R26 reissues; publication lag is disclosed.
- C2024 has only 23 positives; intervals are wide.
- Grade B Internet Archive captures are not a live OIG historical archive.
- C2022 M6-family scores are validation-tainted because C was selected on C2022.

## 16. Allowed claims

Benchmark-scale discrimination does not carry over at comparable strength to the future-exclusion proxy, although some aggregate provider signal persists.

## 17. Forbidden claims

- PotentialFraud was generated from reimbursement.
- LEIE is fraud ground truth.
- All public insurance-fraud benchmarks are invalid.
- Provider volume causes exclusion.
- External AUROC measures identical-task generalization.
- Internet Archive Grade B sources equal a live official historical archive.
- Absence of an observed prior exclusion means never previously excluded.
- The study has full pre-2018 washout.

## 18. Exact reproducibility command

From repository root, after official PUF CSVs are present under `research/experiment_2/raw/puf/` (or re-download via the extractor):

```
research/experiment_0/.venv/bin/python -m pytest -q research/experiment_2/tests
research/experiment_0/.venv/bin/python research/experiment_2/extract_puf_features.py 2018 2019 2020 2021 2022 2023 2024
research/experiment_0/.venv/bin/python research/experiment_2/run_experiment_2.py
research/experiment_0/.venv/bin/python research/experiment_2/write_experiment_2_result.py
```

## 19. Created files

```
research/experiment_2/run_experiment_2.py
research/experiment_2/models.py
research/experiment_2/features.py
research/experiment_2/cohorts.py
research/experiment_2/metrics.py
research/experiment_2/bootstrap.py
research/experiment_2/preprocess.py
research/experiment_2/gate.py
research/experiment_2/extract_puf_features.py
research/experiment_2/config/experiment_2.yaml
research/experiment_2/tests/test_experiment_2.py
research/experiment_2/results/rolling_oot_results.csv
research/experiment_2/results/final_test_results.csv
research/experiment_2/results/pooled_oot_results.csv
research/experiment_2/results/experiment_2_results.json
research/experiment_2/results/bootstrap_results.json
research/experiment_2/results/outcome_versioning_results.csv
research/experiment_2/manifests/pre_execution_manifest.json
research/experiment_2/manifests/model_selection_lock.json
research/experiment_2/manifests/final_run_manifest.json
docs/EXPERIMENT_2_RESULT.md
```

## 20. Git / source integrity

Recorded in `research/experiment_2/manifests/final_run_manifest.json`. Production `src/` and Experiments 0/1 were not edited. Raw OIG monthly files and the current LEIE snapshot were not modified. Official PUF CSVs were downloaded to `research/experiment_2/raw/puf/` and SHA-256-verified against the frozen catalog hashes.

---

*End of Experiment 2 record. Do not train new model families. Independently audit before any paper claim ledger freeze.*
