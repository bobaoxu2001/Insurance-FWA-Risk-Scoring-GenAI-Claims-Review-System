# Experiment 0 — Frozen Result

**Protocol:** `docs/RELIABILITY_AUDIT_RESEARCH_PROTOCOL.md`
**Protocol YAML:** `docs/RELIABILITY_AUDIT_PROTOCOL.yaml`
**Status:** COMPLETE
**Gate A:** PASS
**Dataset:** `data/processed/provider_modeling_table.csv` (5,410 providers)
**Target:** `PotentialFraud` (0/1; 506 positives, 9.35%)
**Split:** sklearn `train_test_split(test_size=0.2, random_state=42, stratify=y)`
**Seed:** 42
**RF AUROC:** 0.9501
**Volume AUROC:** 0.9394
**AUROC Delta:** 0.0107
**Recovery Ratio:** 0.9887 (98.87%)
**RF 95% CI:** [0.9243, 0.9732]
**Volume 95% CI:** [0.9158, 0.9597]
**Paired Delta 95% CI:** [−0.0049, 0.0273]
**Historical RF AUROC:** 0.9526 (`outputs/reports/model_metrics.json`)
**Reproduction difference:** 0.0025 (tolerance 0.010; reproduced)
**Conclusion:** Under the official leaky 80/20 seed-42 split, a raw `total_reimbursed` ranker recovers 98.87% of the reproduced Random Forest AUROC and sits 0.0107 AUROC below it. Frozen H1 is **PASS**. Gate A is **PASS**.

---

## 1. Exact benchmark reconstruction

Reconstructed from `src/modeling.py` + `config.py`, not from README.

| Item | Source of truth | Value used |
|---|---|---|
| Dataset file | `modeling.py` `load_data()` prefers `data/processed/provider_modeling_table.csv` | same path |
| Target | `_detect_target`: first of `PotentialFraud`, `fraud_label` | `PotentialFraud` present; values already `{0,1}` |
| Features | `_get_model_features`: numeric columns except IDs, target, `rule_based_risk_score` | **32** columns (list in results JSON) |
| Preprocessing | `prepare_features`: `fillna(df[cols].median())` **before** split | same leaky full-table median |
| Split | `train_test_split(..., test_size=0.2, random_state=42, stratify=y)` | exact match to frozen protocol |
| RF | `RandomForestClassifier(n_estimators=200, class_weight="balanced", max_depth=12, random_state=42, n_jobs=-1)` | exact match |
| Score | `predict_proba(X_test)[:, 1]` | continuous, not hard labels |
| AUROC | `sklearn.metrics.roc_auc_score` | same |

`RANDOM_SEED` in `config.py` is 42. Frozen YAML `official_kaggle_split` matches this implementation. **No PROTOCOL / IMPLEMENTATION SPLIT MISMATCH.**

`total_reimbursed` is one of the 32 RF inputs. The volume baseline is **not** a one-feature fitted model; it is the raw column used as a ranking score.

---

## 2. Dataset and split counts

| Quantity | Value |
|---|---:|
| Total N | 5410 |
| Train N | 4328 |
| Test N | 1082 |
| Train positive / negative | 405 / 3923 |
| Test positive / negative | 101 / 981 |
| Train prevalence | 0.0936 |
| Test prevalence | 0.0933 |
| Stratified | yes |
| Seed | 42 |
| Features in RF | 32 |

Deterministic split hashes (see `research/experiment_0/results/experiment_0_results.json`):

- train Provider IDs SHA-256: `df1818c87f493e585aaca7026450e53c469b83f821964ab75618ac2eb3283908`
- test Provider IDs SHA-256: `fd4c069686ea05cdf6ec70bdd49c4c42966aa4c12721dfa735f6aa4728abcc30`
- train index SHA-256: `b2e34388afb8134341e7638098922c6000466fbf757a494b7f417474f5afa4b7`
- test index SHA-256: `48603c032ae3bb931d7b7b0b0a0bf2765ffba2eb5fde127d520e5f004c29dc26`

---

## 3. Hashes (pre-run = post-run)

| File | SHA-256 | Bytes |
|---|---|---:|
| `data/processed/provider_modeling_table.csv` | `302c9bad44399391fee3058cb307ff6a8d766b0440ea1f8bf68b96d84ea887dd` | 1,590,320 |
| `data/raw/Train-1542865627584.csv` | `09315a0e0c262ddfb91df15df76b196a80de2ff1001fad46b362b562df2e7e43` | 87,094 |
| `data/raw/Train_Beneficiarydata-1542865627584.csv` | `1fb7fb14efeaae04b970bfeb3176cdf938c755748217377109081d6dae01ecfd` | 11,444,821 |
| `data/raw/Train_Inpatientdata-1542865627584.csv` | `395bc2d01a102bf44a26ba4b36c63e7086943eaf2d5d1489c776bf47d1613ac0` | 8,572,555 |
| `data/raw/Train_Outpatientdata-1542865627584.csv` | `f532ed7e25f50d6abf3ba89ceeb2a23e2a352792f90d086b13999a561fd23889` | 77,391,090 |
| `src/modeling.py` | `aeed886d11e22aac3d16d10e50336d432d9886af5e1337a4fdefff450b29136b` | 23,996 |
| `config.py` | `1f79ac8d0d1b88099a88f4815092eb9e85c529af470e47dec294f3b3dc639b20` | 576 |

All input hashes were unchanged after the run.

---

## 4. RF reproduction

| Claim location | Historical AUROC | \|reproduced − historical\| |
|---|---:|---:|
| `outputs/reports/model_metrics.json` (**primary**) | 0.9526 | 0.002463 |
| `README.md` | 0.9526 | 0.002463 |
| `outputs/reports/executive_summary.md` | 0.9535 | 0.003363 |
| `resume_bullets.md` | 0.9535 | 0.003363 |

Reproduced RF test AUROC = **0.9501367567949454**.

Protocol abort rule: `abs(B6 − 0.9526) > 0.010` → INVALID. Observed 0.0025 **< 0.010**.

**RF_AUROC_REPRODUCED = YES**

The 0.0025 gap is consistent with a different scikit-learn version (this run: **1.9.0**; historical run unpinned). Hyperparameters were not adjusted to chase 0.9526.

Environment: CPython 3.12.13, numpy 1.26.4, pandas 3.0.5, sklearn 1.9.0, isolated `research/experiment_0/.venv`.

---

## 5. Volume baseline definition

- Column: **`total_reimbursed` only**
- Score: raw values on the same test rows
- Orientation: **higher reimbursement = higher risk**, locked from protocol §7 B1 **before** test AUROC was computed
- No log transform, no z-score, no train/test scaling, no fitted LR/RF on one column
- Zero NaNs on the test column; raw values equal the imputed test column (no missingness to fill)

This is **not** the earlier full-table forensic 0.9375. That number used all 5,410 rows. Experiment 0 uses the official test split only.

---

## 6. Frozen threshold evaluation

Point estimates:

- \(A_F = 0.950137\)
- \(A_V = 0.939418\)
- \(\Delta = A_F - A_V = 0.010719\)
- Recovery \(= A_V / A_F = 0.988719\)

H1 PASS if recovery ≥ 0.95 **or** Δ ≤ 0.030.

- Recovery 0.9887 ≥ 0.95 → **true**
- Δ 0.0107 ≤ 0.030 → **true**

H1 FAIL only if Δ > 0.050 **and** recovery < 0.90. Both false.

**Frozen H1: PASS**

Bootstrap intervals were **not** used to change this decision.

---

## 7. Paired-bootstrap result

- 1,000 stratified paired resamples of the **fixed test set**
- Unit: test provider row
- Seed: 42
- Class counts preserved inside each replicate

| Quantity | Point | 95% percentile CI |
|---|---:|---|
| RF AUROC | 0.9501 | [0.9243, 0.9732] |
| `total_reimbursed` AUROC | 0.9394 | [0.9158, 0.9597] |
| Paired Δ (RF − volume) | 0.0107 | [−0.0049, 0.0273] |

The paired Δ CI includes 0. That is compatible with a very small residual and is **not** a redefinition of H1.

---

## 8. Gate A decision

# GATE_A_PASS

The benchmark’s headline discrimination is substantially recoverable from the predeclared provider-reimbursement ranking score under the same official split.

Protocol mapping: Gate A passes if H1 is supported. H1 is supported.

---

## 9. Sanity checks

All passed:

- no NaNs in RF or volume scores
- both scores aligned to the same 1,082 test rows
- target is `PotentialFraud`, positive class = 1
- train/test index overlap = 0
- volume not standardized; not a fitted one-feature model
- AUROC from `predict_proba` / continuous reimbursement, not hard labels
- RF `n_features_in_` = 32 = reconstructed feature list
- imputation matches existing full-table-median-before-split implementation

---

## 10. Interpretation limits

Experiment 0 **does not** prove:

- that `PotentialFraud` was literally constructed from reimbursement
- that the benchmark authors intentionally leaked the target
- that volume is the only signal
- that real fraud is predictable from reimbursement
- that LEIE validates or refutes the benchmark
- that published literature is invalid
- that the benchmark is fraudulent or improperly created

Narrow claim that **is** supported:

> Under the official 80/20 seed-42 split, the current leaky Random Forest’s test AUROC is substantially recoverable using a trivial `total_reimbursed` ranking score.

---

## 11. Files created

```
research/experiment_0/README.md
research/experiment_0/run_experiment_0.py
research/experiment_0/.venv/          (local, gitignored; not a paper artifact)
research/experiment_0/results/experiment_0_results.json
research/experiment_0/results/experiment_0_results.csv
research/experiment_0/results/bootstrap_summary.json
research/experiment_0/manifests/data_manifest.json
research/experiment_0/manifests/run_manifest.json
docs/EXPERIMENT_0_RESULT.md
```

Rerun from repo root:

```bash
research/experiment_0/.venv/bin/python research/experiment_0/run_experiment_0.py
```

---

## 12. Git / source-integrity state after execution

- Branch: `master`
- HEAD: `c96da72445e126ff714b973cd16455b00de6de10`
- Production `src/`, `app.py`, `config.py`, `data/`, models, and README: **unchanged**
- Raw and processed input SHA-256: **identical** to pre-run
- Working tree additions: `docs/` (prior audits + this result) and `research/experiment_0/`
- No hyperparameter search
- No other volume columns evaluated for selection
- No LEIE, calibration, selective-prediction, review-budget, or LLM work

---

*End of Experiment 0 record. Later experiments were not run.*
