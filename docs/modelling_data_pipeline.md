# Modelling Data Pipeline (Week 7 foundation)

> **Historical document, kept for reference.** Do not follow its run commands: they can repeat recorded evaluations or
> overwrite recorded results. See the [README](../README.md) for how to run the project, and
> [technical_documentation.md](technical_documentation.md) and [model_evaluation.md](model_evaluation.md) for the current text.

This document describes the leakage-safe data preparation that every Week 7 model will use. It covers data loading,
train-fitted imputation and feature engineering only. **No model is trained here.**

## 1. Why this layer exists

`src/clean_machine_readings.py` fills the 14,000 missing temperatures with each machine's median **computed over all
100,000 rows**, so validation and test readings influence the values seen in training (documented in
`docs/feature_engineering_report.md`, §11.5). The effect is small (train-only and full-data machine medians differ by at
most 0.45 °C), but it is still leakage.

Rather than changing the cleaning script, the modelling code:

1. puts those values back to `NaN` using the `temperature_missing` flag the cleaning script recorded *before* imputing,
2. re-imputes inside a scikit-learn `Pipeline` that is fitted on the **training split only**,
3. rebuilds the five engineered features **after** imputation, with the exact formulas and frozen thresholds of
   `02_feature_engineering.ipynb`.

No imputed temperature crosses 90 °C under either scheme, so all five engineered features are identical to the stored
CSV on every row. The tests in `tests/test_preprocessing_pipeline.py` check this.

## 2. Files

| File | Purpose |
|---|---|
| `config/modelling.yaml` | Every setting: data path, column roles (target, timestamp, split, group, leakage columns, model inputs), frozen thresholds (90 / 80), feature sets A / B / C, random seed |
| `src/modelling/config.py` | `load_config()` reads and validates the YAML, rejects leakage or target columns in model inputs or feature sets, and resolves paths against the repo root |
| `src/modelling/data.py` | `prepare_datasets()` loads the feature-engineered CSV, restores the NaNs, separates the splits by the existing `data_split` column (with a strict chronological check), and builds X / y |
| `src/modelling/transformers.py` | `GroupMedianImputer` (train-fitted), `ThresholdFeatureEngineer` (stateless), `ColumnSelector` |
| `src/modelling/pipeline.py` | `build_preprocessing_pipeline(feature_set)` chains the three transformers for set `"A"`, `"B"`, `"C"` or an explicit column list (for ablations) |
| `tests/` | pytest suite (§5) |
| `pytest.ini` | Makes the repo root importable and points pytest at `tests/` |

## 3. How it works

```
data/feature_engineered_machine_readings.csv
        │  load_feature_engineered_data()   check columns, parse timestamps, check split labels
        ▼
restore_missing_temperature()               temperature = NaN where temperature_missing == 1
        │
        ▼
split_by_data_split()                       train 70,000 | validation 15,000 | test 15,000
        │                                   (existing labels; train < validation < test in time)
        ▼
build_xy()                                  X = model_inputs, y = maintenance_required
        │
        ▼
Pipeline (fit on X_train ONLY)
  1. GroupMedianImputer        learns per-machine + global training medians; drops machine_id
  2. ThresholdFeatureEngineer  adds the 5 features (temperature > 90, vibration_abs > 80); learns nothing
  3. ColumnSelector            keeps feature set A, B or C
```

**Model inputs (X):** `machine_id` (for grouping only; the imputer drops it), `temperature`, `vibration`,
`vibration_abs`, `humidity`, `pressure`, `energy_consumption`, `temperature_missing`. Signed `vibration` and
`temperature_missing` are carried through so that later ablations can use them. They are not part of sets A, B or C.

**Never in X:** `maintenance_required` (target), `timestamp`, `data_split`, and the leakage columns `failure_type`,
`anomaly_flag`, `downtime_risk`, `machine_status`, `predicted_remaining_life`. The stored engineered columns are
also left out, because the pipeline rebuilds them.

**Feature sets** (identical to the notebook; a test reads them straight from the notebook):

| Set | Columns |
|---|---|
| A | temperature, vibration_abs, humidity, pressure, energy_consumption |
| B | temperature, vibration_abs, high_temperature, temperature_excess, high_vibration, vibration_excess, combined_sensor_risk |
| C | B without combined_sensor_risk |

### Usage

```python
from src.modelling.data import prepare_datasets
from src.modelling.pipeline import build_preprocessing_pipeline

data = prepare_datasets()                          # reads config/modelling.yaml
prep = build_preprocessing_pipeline("B")
prep.fit(data.X_train)                             # training split only
X_val_ready = prep.transform(data.X_val)           # nothing is learned here
```

Model code should append its estimator to this pipeline (for example `Pipeline([*prep.steps, ("model", ...)])`) so
that a single `fit(X_train, y_train)` fits preprocessing and model together on training data.

### Imputation fallback rules (`GroupMedianImputer`)

| Situation at `transform` | Value used |
|---|---|
| Machine seen in training with observed temperatures | That machine's training median |
| Machine not seen in training | Global training median |
| Machine seen, but all its training temperatures missing | Global training median |
| `machine_id` itself missing | Global training median |
| Temperature observed | Unchanged |

## 4. Prerequisites

The CSV is git-ignored, so it has to be regenerated on a fresh clone:

```bash
python src/clean_machine_readings.py        # -> data/cleaned_machine_readings.csv
# then run 02_feature_engineering.ipynb top to bottom
#                                             -> data/feature_engineered_machine_readings.csv
pip install -r requirements.txt             # includes pyyaml and pytest
```

## 5. Running the tests

From the repository root:

```bash
python -m pytest              # all tests
python -m pytest -v           # one line per test
python -m pytest tests/test_preprocessing_pipeline.py
```

| Test file | What it checks |
|---|---|
| `test_data.py` | Split sizes, chronological order, NaN restoration (matches `temperature_missing` and the raw CSV), X/y separation, exclusion of target, timestamp, split, leakage and stored engineered columns |
| `test_group_median_imputer.py` | Medians equal training-only medians and differ from full-data medians; fallbacks for unseen, all-missing and missing machine ids; `machine_id` dropped; no state change during `transform`; input validation |
| `test_threshold_feature_engineer.py` | Frozen 90 / 80 thresholds, strict `>` at the boundary, exact excess values, combined risk as logical AND, statelessness, refusal of NaN inputs |
| `test_preprocessing_pipeline.py` | Features equal the stored CSV on all 100,000 rows; feature sets equal the notebook's; forbidden columns never in the output; corrupting validation/test rows leaves the fitted medians and training output unchanged |

Tests that need the data CSV are **skipped** (not failed) if it hasn't been generated. Check the summary line for
skips.

## 6. Assumptions and limitations

1. **The split is owned by the notebook.** The modelling code reuses `data_split` (earliest 70% / next 15% / latest
   15% of rows) and only checks that it is chronological. Changing the ratios means changing
   `02_feature_engineering.ipynb`.
2. **`data/cleaned_machine_readings.csv` and the stored `temperature` column still contain full-data imputation.**
   Model code must load data through `prepare_datasets()`, not read those columns directly.
3. **Only temperature is imputed.** It is the only column with missing values. `vibration_abs` is taken from the CSV;
   it is computed per row (`|vibration|`), so it can't leak.
4. **The thresholds came from a full-data EDA first.** They were then re-derived on training data and selected on
   validation (FE report §3 and §11.6), which is what makes them defensible. They are not engineering limits.
5. **Imputation hides some hot readings.** An imputed temperature is about 75 °C, so `high_temperature` is always 0
   for those rows (FE report §11.4). Train-fitted imputation doesn't change this. `temperature_missing` is kept so that
   an ablation can test whether flagging these rows helps.
6. **Outputs are pandas DataFrames.** Any later step (for example `StandardScaler`) should use
   `set_output(transform="pandas")` so feature names survive into permutation importance.
7. **scikit-learn is pinned to 1.9.1** in `requirements.txt` (group decision); other packages are not pinned yet.
   From scikit-learn 1.8, `LogisticRegression(penalty=...)` is deprecated; model code should use
   `C` / `l1_ratio`.
