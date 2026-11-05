# Experiment 1

Feature-family decomposition (1A), within-volume evaluation (1B), incremental
safe signal (1C). Frozen lists live in `feature_sets.py` and
`docs/EXPERIMENT_1_PROTOCOL.yaml`.

## Run from repository root

```bash
research/experiment_0/.venv/bin/python -m pytest -q research/experiment_1/tests
research/experiment_0/.venv/bin/python research/experiment_1/run_experiment_1.py
```

Uses the Experiment 0 isolated venv (scikit-learn). Does not modify production
code or Experiment 0 artifacts.
