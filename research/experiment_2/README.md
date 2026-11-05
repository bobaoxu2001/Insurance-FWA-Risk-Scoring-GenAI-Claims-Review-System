# Experiment 2 — temporal external validity

Binding protocol: `docs/EXPERIMENT_2_PRE_RUN_FREEZE.md` (Amendment 01 adopted).

Historical pre-amendment files `docs/EXPERIMENT_2_SCOPE.md` and `docs/EXPERIMENT_2_PROTOCOL.yaml` are preserved and are **not** the binding label construction.

## Reproduce

From the repository root, using the Experiment 0/1 research venv (sklearn 1.9.0):

```
research/experiment_0/.venv/bin/python -m pytest -q research/experiment_2/tests
research/experiment_0/.venv/bin/python research/experiment_2/extract_puf_features.py 2018 2019 2020 2021 2022 2023 2024
research/experiment_0/.venv/bin/python research/experiment_2/run_experiment_2.py
research/experiment_0/.venv/bin/python research/experiment_2/write_experiment_2_result.py
```

The extractor re-downloads official CMS by-Provider CSVs into `research/experiment_2/raw/puf/` and **aborts** if SHA-256 differs from the freeze.

C2024 is not scored until `manifests/model_selection_lock.json` is written.

## Do not

- Use the superseded survivor-biased counts 31 / 19 / 14 / 21 / 31 / 27 / 22.
- Treat LEIE as fraud ground truth.
- Random-split the PUF as the primary estimate.
- Train new model families after seeing C2024.
