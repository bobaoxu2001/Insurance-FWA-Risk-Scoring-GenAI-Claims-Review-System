# Experiment 0

Official-split reproduction of the repository Random Forest versus the
predeclared `total_reimbursed` ranking baseline.

## Run (from repository root)

One command after the isolated venv exists:

```bash
research/experiment_0/.venv/bin/python research/experiment_0/run_experiment_0.py
```

One-time environment (does not touch production deps):

```bash
uv venv --python 3.12 research/experiment_0/.venv
uv pip install --python research/experiment_0/.venv/bin/python 'numpy<2' pandas scikit-learn
```

## What this script does

1. Reconstructs `src/modeling.py` random-split RF (80/20, seed 42, stratify, leaky full-table median impute).
2. Confirms RF test AUROC is within 0.010 of committed 0.9526.
3. Scores `total_reimbursed` as a higher=riskier ranker on the same test rows.
4. Applies frozen H1 / Gate A thresholds.
5. Writes JSON/CSV + bootstrap summary. Does not tune anything or try other columns.

## Outputs

- `results/experiment_0_results.json`
- `results/experiment_0_results.csv`
- `results/bootstrap_summary.json`
- `manifests/data_manifest.json`
- `manifests/run_manifest.json`

Narrative summary: `docs/EXPERIMENT_0_RESULT.md`
