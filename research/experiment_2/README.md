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

## Source checkout checks

Run `FWA_SOURCE_CHECKOUT=1 python -m pytest --import-mode=importlib -q` on a
clean clone. CI fails on a skipped test. Its Experiment 2 checks use the
following inputs.

- Rebuild the exact seven positive label files in a temporary directory from
  the existing pre-execution manifest. Verify their original counts, sizes
  and SHA-256 digests. Temporary files are removed after each test.
- Exercise the cohort builder for all seven years at the frozen sizes. In
  this mode only, generated `fixture-` IDs supply the remaining population
  and washouts. These test inputs must never be used for empirical estimates.
- Cross-check the fixed LEIE digest, byte count and role across the three
  frozen records. Verify the inventory digest and month coverage of all 26
  official and 84 archived files in `tests/supplement_digests.json`.
  This inventory contains only filenames and checksums.

For the original file checks run without `FWA_SOURCE_CHECKOUT` in the research
workspace. The suite uses the original population and washout IDs, verifies
the eligible and PUF set hashes, and hashes the actual LEIE and all 110
monthly files. If either raw or derived inputs are present, these checks
are mandatory even with the environment variable set. A partial snapshot
fails. The source profile cannot establish byte integrity of absent files.
