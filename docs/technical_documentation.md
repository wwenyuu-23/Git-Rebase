# Technical Documentation — Machine Maintenance Prediction (EGT309)

This document describes how the data is prepared and how the modelling code is organised: cleaning, feature
engineering, chronological splitting, leakage prevention, train-fitted imputation and the reusable Python modules.
Model results are in [model_evaluation.md](model_evaluation.md).

It consolidates the earlier documents listed in [§13](#13-source-documents), which are kept for reference.
Every number here comes from the project's notebooks, results CSVs or `saved_model/model_metadata.json`.

---

## 1. Problem and data

The goal is to predict whether a machine needs maintenance (`maintenance_required`: 0 = no, 1 = yes) from its sensor
readings, so that an alert system can warn the maintenance team before an unscheduled failure
([Problem Statement.pdf](Problem%20Statement.pdf)).

| Item | Value |
|---|---|
| Raw file | `data/proj_machine_readings.csv` (committed) |
| Records / raw columns | 100,000 / 13 |
| Machines | 50 (`machine_id` is a category label, not a quantity) |
| Period | 1 Jan 2025 00:00 – 11 Mar 2025 10:39 (about 69.4 days) |
| Frequency | one reading per minute across the fleet (exactly 1-minute gaps) |
| Target | 80,303 negatives (80.3%), 19,697 positives (19.7%), ratio about 4.1 : 1; no-skill PR-AUC = 0.197 |

**Column roles** (units from the Problem Statement):

| Role | Columns |
|---|---|
| Identifiers | `timestamp`, `machine_id` |
| Sensors | `temperature` (°C), `vibration` (mm/s), `humidity` (%), `pressure` (bar), `energy_consumption` (kWh) |
| Derived (leakage, never model inputs) | `machine_status`, `anomaly_flag`, `predicted_remaining_life`, `failure_type`, `downtime_risk` |
| Target | `maintenance_required` |

Vibration is reported in **mm/s**. The **sign convention is not explained**: 6,703 raw readings are negative. The
original signed column is therefore kept unchanged, and the magnitude `vibration_abs = |vibration|` is used for
modelling.

## 2. Data cleaning

Script: [src/clean_machine_readings.py](../src/clean_machine_readings.py). Run it from the repository root with
`python src/clean_machine_readings.py`, or reuse `clean_readings()` / `run_cleaning()` (added in PR #16). The raw CSV is
never overwritten; `run_cleaning()` refuses an output path equal to its input.

| Output (git-ignored) | Content |
|---|---|
| `data/cleaned_machine_readings.csv` | 100,000 rows × 15 columns |
| `data/data_cleaning_output.txt` | Full text report of the run |

| Step | What it does | Result on this data |
|---|---|---|
| 1. Load | Reads the raw CSV and checks the 13 expected columns | 100,000 × 13 |
| 2. Missing values | Counts missing values before cleaning | Only `temperature`: 14,000 (14.0%) |
| 3. Missing indicator | Adds `temperature_missing` (1 = originally missing) **before** imputing | 14,000 flagged |
| 4. Temperature imputation | Fills each missing temperature with that machine's median (overall median as fallback) | 0 missing afterwards; machine medians 74.5–75.8 °C |
| 5. Vibration | Keeps signed `vibration` unchanged, adds `vibration_abs` = abs(`vibration`) | 6,703 negative readings kept |
| 6. Duplicates | Counts exact duplicates and repeated `machine_id` + `timestamp` keys | 0 and 0 |
| 7. Timestamps | Parses with the explicit day-first format `%d/%m/%Y %H:%M` | 0 invalid |
| 8. Categories | Checks `machine_status` ∈ {0,1,2}, `anomaly_flag` ∈ {0,1}, the 5 `failure_type` labels and the target | No unexpected values |
| 9. Outliers | Reports IQR fences only; **nothing is removed or capped**, because high values may be genuine fault signals | e.g. temperature 2,313 and `vibration_abs` 714 readings outside the fences |
| 10–11. Validate and save | Final checks, then writes the cleaned CSV and the report | 100,000 × 15, no missing values |

**Day-first timestamps.** Raw timestamps look like `15/1/2025 19:33`. Without the explicit format, pandas guesses
month-first, which turns days above 12 into `NaT` and swaps day and month in the rest. The feature engineering
notebook checks the date range to prove the fix was applied.

**Known leakage in this step.** The per-machine medians are computed over **all 100,000 rows**, so validation and
test readings influence the values filled into training rows. The effect is tiny (training-only and full-data
machine medians differ by at most 0.45 °C), but the modelling code removes it anyway (§6).

## 3. Chronological split

The split was defined in `02_feature_engineering.ipynb` and is stored in the `data_split` column, which all later stages
reuse. `src/feature_engineering.py` (PR #16) produces the same labels from `split_boundaries` in the config (0.70 / 0.85).

| Split | Rows | Period | Positive rate | Role |
|---|---|---|---|---|
| Train (earliest 70%) | 70,000 | 1 Jan – 18 Feb | 19.65% | fit models, imputation and cross-validation |
| Validation (next 15%) | 15,000 | 18 Feb – 1 Mar | 20.11% | compare models, choose thresholds, final model and decision threshold |
| Test (latest 15%) | 15,000 | 1 Mar – 11 Mar | 19.52% | final checks only (see below) |

- Rows are never shuffled, so every model is evaluated on readings later than those it was trained on.
- `split_by_data_split()` re-checks that train < validation < test in time and fails otherwise.
- Hyperparameter tuning uses `TimeSeriesSplit` **inside the training split** (see
  [model_evaluation.md §7](model_evaluation.md#7-hyperparameter-tuning)), so validation stays independent of tuning.

**How the test split was used.** It was used at two evaluation points, and never to change a decision:

1. **Feature engineering:** the frozen sensor thresholds and the rule `temperature > 90 OR vibration_abs > 80` were
   evaluated once on test (§4.4), after being chosen on training and validation.
2. **Final model (Stage 4):** the final model was evaluated once on test, after the model and decision threshold
   were frozen in commit `7b4766a`. The rule was reported again on test as a reference.

Notebooks 02 and 06 contain these evaluations and are kept as historical records: **do not re-run them**. The training
pipeline (`src/run_pipeline.py`) discards the test rows and never scores them.

The test rows are also present when data is loaded (`prepare_datasets()` returns `X_test` / `y_test`), and the full
dataset was seen in the EDA and in the cleaning-step imputation. The training and tuning functions never receive the
test split. `tests/test_run_training.py` replaces it with an object that fails on any access to prove this for the
training command.

## 4. Feature engineering

Notebook: [02_feature_engineering.ipynb](../02_feature_engineering.ipynb). Input: `data/cleaned_machine_readings.csv`.
Output (git-ignored): `data/feature_engineered_machine_readings.csv`. The notebook checks that the input is the
corrected cleaned file (columns, time order, date range, `vibration_abs == |vibration|`), and an MD5 fingerprint
confirms the cleaned file is not modified.

`python -m src.feature_engineering` (PR #16) builds the same CSV without Jupyter, reusing `ThresholdFeatureEngineer` and
the frozen config thresholds. The threshold analysis itself (§4.1–4.4) exists only in the notebook.

### 4.1 Why the thresholds had to be tested

In the EDA, no healthy reading had temperature above 90 °C or `vibration_abs` above 80 mm/s. Those values were
observed in the **full** dataset, test period included, so using them untested would be selection leakage. They are
also **not engineering limits**: no machine specification was provided.

**Selection rule (fixed before validation was examined):** a threshold qualifies only if its precision is at least
0.99 on **both** training and validation; among qualifying thresholds, choose the highest validation recall. Rules
that maximise precision alone (every threshold from 90 to 105 °C has precision 1.0, but recall falls to 0.6%) or
F1 of a single indicator ("flag everything" already scores F1 ≈ 0.33) were rejected.

### 4.2 Threshold sensitivity (training data, rule "flag if value > threshold")

| Temperature (°C) | Flagged | TP | FP | Precision | Recall | % flagged |
|---|---|---|---|---|---|---|
| 75 | 36,634 | 8,865 | 27,769 | 0.242 | 0.645 | 52.3 |
| 80 | 18,638 | 6,133 | 12,505 | 0.329 | 0.446 | 26.6 |
| 85 | 9,607 | 4,867 | 4,740 | 0.507 | 0.354 | 13.7 |
| 89 | 4,850 | 4,179 | 671 | 0.862 | 0.304 | 6.9 |
| 89.5 | 4,452 | 4,119 | 333 | 0.925 | 0.300 | 6.4 |
| **90** | **4,065** | **4,065** | **0** | **1.000** | **0.296** | **5.8** |
| 95 | 1,354 | 1,354 | 0 | 1.000 | 0.098 | 1.9 |
| 100 | 351 | 351 | 0 | 1.000 | 0.026 | 0.5 |
| 105 | 81 | 81 | 0 | 1.000 | 0.006 | 0.1 |

| `vibration_abs` (mm/s) | Flagged | TP | FP | Precision | Recall | % flagged |
|---|---|---|---|---|---|---|
| 50 | 34,973 | 7,471 | 27,502 | 0.214 | 0.543 | 50.0 |
| 60 | 17,687 | 4,423 | 13,264 | 0.250 | 0.322 | 25.3 |
| 70 | 6,447 | 2,433 | 4,014 | 0.377 | 0.177 | 9.2 |
| 79.5 | 1,716 | 1,613 | 103 | 0.940 | 0.117 | 2.5 |
| **80** | **1,587** | **1,587** | **0** | **1.000** | **0.115** | **2.3** |
| 90 | 272 | 272 | 0 | 1.000 | 0.020 | 0.4 |
| 100 | 35 | 35 | 0 | 1.000 | 0.003 | 0.05 |
| 110 | 1 | 1 | 0 | 1.000 | 0.0001 | 0.001 |

The highest healthy temperature in **training data alone** is exactly 90.0 °C, and the highest healthy
`vibration_abs` is exactly 80.0 mm/s. Just below each value precision drops steeply; above it, recall is lost with
no gain in precision.

### 4.3 Selection on validation

| Candidate | Train precision | Val precision | Val recall | Val false alarms | Qualifies? |
|---|---|---|---|---|---|
| temperature > 89.5 | 0.925 | 0.920 | 0.303 | 79 | No |
| **temperature > 90** | 1.000 | 1.000 | **0.299** | 0 | **Yes (selected)** |
| temperature > 90.5 | 1.000 | 1.000 | 0.271 | 0 | Yes |
| vibration_abs > 79.5 | 0.940 | 0.966 | 0.122 | 13 | No |
| **vibration_abs > 80** | 1.000 | 1.000 | **0.119** | 0 | **Yes (selected)** |
| vibration_abs > 80.5 | 1.000 | 1.000 | 0.109 | 0 | Yes |

The choice is robust: with a 0.95 precision bar instead of 0.99, 89.5 °C and 79.5 mm/s would still fail.

| Combination | Train flagged | Train precision | Train recall | Val precision | Val recall |
|---|---|---|---|---|---|
| temp > 90 **AND** vib_abs > 80 | 85 | 1.000 | 0.006 | 1.000 | 0.008 |
| **temp > 90 OR vib_abs > 80** | 5,567 | **1.000** | **0.405** | **1.000** | **0.411** |
| temp > 89 OR vib_abs > 78 | 6,883 | 0.833 | 0.417 | 0.850 | 0.426 |
| temp > 88 OR vib_abs > 78 | 7,848 | 0.748 | 0.427 | 0.765 | 0.435 |
| temp > 85 OR vib_abs > 75 | 12,523 | 0.513 | 0.467 | 0.524 | 0.474 |
| temp > 95 OR vib_abs > 85 | 2,034 | 1.000 | 0.148 | 1.000 | 0.160 |
| temp > 90 OR vib_abs > 70 | 10,141 | 0.604 | 0.446 | 0.633 | 0.460 |
| temp > 85 AND vib_abs > 70 | 873 | 0.632 | 0.040 | 0.682 | 0.038 |

The OR rule captures about 40% of maintenance cases, more than either sensor alone, because the two sensors are
uncorrelated. Loosening it adds 1–6 points of recall for thousands of false alarms.

### 4.4 One-time test check of the frozen thresholds

| Rule | Flagged | TP | FP | Precision | Recall |
|---|---|---|---|---|---|
| temp > 90 | 865 | 865 | 0 | 1.000 | 0.295 |
| vib_abs > 80 | 337 | 337 | 0 | 1.000 | 0.115 |
| temp > 90 OR vib_abs > 80 | 1,183 | 1,183 | 0 | 1.000 | 0.404 |
| temp > 90 AND vib_abs > 80 | 19 | 19 | 0 | 1.000 | 0.007 |

This was reported once and not used to change anything.

### 4.5 Selected thresholds

**`temperature > 90.0` °C and `vibration_abs > 80.0` mm/s** (`thresholds` in `config/modelling.yaml`, "do not
change"). They are re-derived from training data alone, have the highest recall among near-certain thresholds on
training and validation, and sit at the knee of the precision–recall trade-off.

They are **data-driven predictive thresholds, not engineering limits**: they mark where this dataset's label switches
to 1. The very sharp boundary suggests the label was generated by a rule near these values (an assumption). If
manufacturer limits become available, they should be compared with these values.

### 4.6 The five engineered features

| Feature | Definition | Non-zero rows | Purpose |
|---|---|---|---|
| `high_temperature` | 1 if temperature > 90 | 5,832 (5.8%) | Encodes the step in risk at 90 °C, which a linear model cannot form from raw temperature |
| `temperature_excess` | max(temperature − 90, 0) | 5,832; median 3.3, max 31.9 | Size of the exceedance |
| `high_vibration` | 1 if vibration_abs > 80 | 2,284 (2.3%) | Same step for vibration magnitude |
| `vibration_excess` | max(vibration_abs − 80, 0) | 2,284; median 4.2, max 33.8 | Size of the vibration exceedance |
| `combined_sensor_risk` | high_temperature × high_vibration | 127 (0.13%) | Interaction (logical AND) |

Comparisons are strict (`>`), so a reading of exactly 90.0 °C is not flagged. Every reading with a non-zero
engineered feature is class 1 (precision 1.000 in every split), but `combined_sensor_risk` captures only 0.6% of
positives, so 100% precision alone does not make a feature useful.

| Indicator (value > 0) | On for | Precision | % of positives captured | Maintenance rate when off |
|---|---|---|---|---|
| `high_temperature` / `temperature_excess` | 5,832 | 1.000 | 29.6% | 14.7% |
| `high_vibration` / `vibration_excess` | 2,284 | 1.000 | 11.6% | 17.8% |
| `combined_sensor_risk` | 127 | 1.000 | 0.6% | 19.6% |

Recall is stable over time (`high_temperature` 29.6 / 29.9 / 29.5% for train / validation / test). Because every
reading with a positive excess is class 1, the size of the excess cannot separate the classes further within this
dataset.

**Correlation with the target (training split, leakage columns excluded):** high_temperature 0.50,
temperature_excess 0.37, high_vibration 0.31, temperature 0.26, vibration_excess 0.23, vibration_abs 0.11,
combined_sensor_risk 0.07; humidity, pressure and energy_consumption ≈ 0 (|r| ≤ 0.005). The flags correlate about
twice as strongly as the raw sensors, consistent with a step-shaped relationship. Redundant pairs:
high_temperature ↔ temperature_excess (0.74), high_vibration ↔ vibration_excess (0.73), temperature ↔
high_temperature (0.52); `combined_sensor_risk` is a subset of both flags. Temperature-based and vibration-based
features are uncorrelated with each other (|r| ≈ 0), so they carry independent information. Correlation is linear,
one feature at a time and in-sample, so it is not proof of predictive value.

**Distributions:**

- `temperature`: mean 75.0 °C, median 75.1, SD 9.3, range 35.6–121.9. There is a spike at about 75 °C (about 17,000
  readings) caused by imputing the 14,000 missing values; all 50 machine medians lie between 74.5 and 75.8 °C.
- `vibration_abs`: mean 50.0 mm/s, median 50.0, SD 15.0, range 0.02–113.8, roughly bell-shaped with no spike.
- All engineered features are sparse (25th, 50th and 75th percentiles are 0) and the excess features are
  right-skewed.
- The healthy class never exceeds 90 °C or 80 mm/s; the maintenance class has a second bump just above each
  threshold. Below the thresholds the two classes overlap almost completely.

### 4.7 Feature sets

| Set | Columns | n | Question |
|---|---|---|---|
| A — original sensors | temperature, vibration_abs, humidity, pressure, energy_consumption | 5 | Baseline with raw sensors |
| B — engineered | temperature, vibration_abs, high_temperature, temperature_excess, high_vibration, vibration_excess, combined_sensor_risk | 7 | Do the engineered features help? |
| C — reduced | B without combined_sensor_risk | 6 | Does the sparse interaction matter? |
| **D — final** | temperature, vibration_abs, high_temperature, high_vibration | 4 | Added after permutation importance by group decision ([model_evaluation.md §6](model_evaluation.md#6-feature-set-d-group-decision)) |

A, B and C live under `feature_sets` in `config/modelling.yaml` and must stay identical to the notebook; a test
reads them from the notebook to check this. D lives under `evaluation.candidate_feature_sets`.

## 5. Leakage prevention

| Measure | Where it is enforced |
|---|---|
| The five derived columns are never inputs. Each of `failure_type != Normal`, `anomaly_flag = 1` (= `downtime_risk > 0`), `machine_status = 2` and `predicted_remaining_life < 20` implies maintenance with zero exceptions, and together they reproduce the target on 100% of rows. | `columns.leakage` in the config; `load_config()` rejects leakage or target columns in model inputs or feature sets; tests check X |
| `timestamp`, `data_split` and the target never enter X (the EDA found no time-of-day, day-of-week or trend effect). `machine_id` is used only to group the imputation, then dropped (per-machine maintenance rates of 17.3–21.5% are consistent with chance). | `build_xy()`, `GroupMedianImputer`; `tests/test_data.py` |
| The stored engineered columns are not used as inputs; the pipeline rebuilds them after training-only imputation. | `columns.engineered` in the config; `ThresholdFeatureEngineer` |
| Imputation is re-fitted on training data only (§6). | `restore_missing_temperature()`, `GroupMedianImputer` |
| Thresholds were re-derived on training and chosen on validation (§4). | `02_feature_engineering.ipynb` |
| Chronological split, no shuffling; tuning uses `TimeSeriesSplit` within training, refitting the whole pipeline in every fold. | `split_by_data_split()`, `tuning.py`; `tests/test_tuning.py` checks each fold's imputer uses only that fold's rows |
| Gradient Boosting's `early_stopping` is off, because it would carve a random, non-chronological validation split out of training. | `config/modelling.yaml` |
| Final model and threshold frozen (commit `7b4766a`) before the final model was applied to test. | `final_model` section of the config |

The leakage columns remain in the feature-engineered CSV for reference and are used **only for diagnosis** in the
error analysis.

## 6. Train-fitted group-median imputation

The cleaning script's full-data medians are undone and redone inside the modelling pipeline:

1. `restore_missing_temperature()` sets `temperature` back to `NaN` wherever `temperature_missing == 1`.
2. `GroupMedianImputer` learns per-machine and global temperature medians at `fit` time, which happens on the
   training split only, and fills the gaps at `transform` time without learning anything new.
3. `ThresholdFeatureEngineer` rebuilds the five features **after** imputation.

No imputed temperature crosses 90 °C under either scheme, so all five engineered features equal the stored CSV on
all 100,000 rows; `tests/test_preprocessing_pipeline.py` checks this, and that corrupting validation or test rows
leaves the fitted medians unchanged.

**Fallback rules at `transform`:**

| Situation | Value used |
|---|---|
| Machine seen in training with observed temperatures | That machine's training median |
| Machine not seen in training | Global training median |
| Machine seen, but all its training temperatures missing | Global training median |
| `machine_id` itself missing | Global training median |
| Temperature observed | Unchanged |

**Side effect:** an imputed temperature is about 75 °C, so `high_temperature` is always 0 for those rows, and a hot
reading with a missing temperature can never trigger an alert. If those readings behave like the rest of the data,
roughly 800 genuinely hot readings are masked.

## 7. Modelling pipeline

```
data/feature_engineered_machine_readings.csv
   │ load_feature_engineered_data()   check columns, parse timestamps, check split labels
   ▼
restore_missing_temperature()         temperature = NaN where temperature_missing == 1
   ▼
split_by_data_split()                 train 70,000 | validation 15,000 | test 15,000 (chronological check)
   ▼
build_xy()                            X = model_inputs, y = maintenance_required
   ▼
Pipeline, fitted on X_train only:
  impute    GroupMedianImputer         per-machine + global training medians; drops machine_id
  engineer  ThresholdFeatureEngineer   5 features (temperature > 90, vibration_abs > 80); stateless
  select    ColumnSelector             feature set A, B, C, D or an explicit list
  [scale]   StandardScaler             Logistic Regression only
  model     estimator                  always named "model"
```

**Model inputs (X):** `machine_id` (grouping only), `temperature`, `vibration`, `vibration_abs`, `humidity`,
`pressure`, `energy_consumption`, `temperature_missing`. Signed `vibration` and `temperature_missing` are carried
through for possible ablations but are in no feature set.

Transformers output pandas DataFrames, so feature names survive into permutation importance. scikit-learn is pinned
to **1.9.1**. From 1.8, `LogisticRegression(penalty=...)` is deprecated, so regularisation is set through `C`.

## 8. Reusable Python modules

**Data stages (`src/`):**

| Module | Main contents | Purpose |
|---|---|---|
| `clean_machine_readings.py` | `clean_readings()`, `run_cleaning()`, `build_report()` | Raw CSV → cleaned CSV and text report (§2). Imports no other project module, so it can be run by path |
| `run_pipeline.py` | `run_pipeline()`, `check_frozen_settings()`, `check_paths()`, `save_outputs()` | Runs every stage from the raw CSV to the trained final model; writes to `data/` and `outputs/` (§10) |
| `feature_engineering.py` | `engineer_features()`, `add_threshold_features()`, `add_chronological_split()`, `run_feature_engineering()` | Cleaned CSV → feature-engineered CSV (§3–4) |

**Experiments (not part of the pipeline; write to `outputs/`, git-ignored):**

| Module | Purpose |
|---|---|
| `run_experiments.py`, `modelling/experiments.py`, `modelling/temporal_features.py` | Feature and threshold experiments ([report](feature_experiments.md)); settings in `config/experiments.yaml` |
| `recheck_experiment.py` | Temperature re-check estimate ([report](temperature_recheck_experiment.md)) |

**Modelling package (`src/modelling/`):**

| Module | Main contents | Purpose |
|---|---|---|
| `config.py` | `load_config()`, `validate_config()`, `ConfigError`, `REPO_ROOT` | Reads `config/modelling.yaml`, validates it (rejects leakage/target columns in inputs or feature sets) and resolves paths against the repo root |
| `data.py` | `prepare_datasets()`, `load_feature_engineered_data()`, `restore_missing_temperature()`, `split_by_data_split()`, `build_xy()`, `DatasetSplits` | Leakage-safe loading and splitting in one call |
| `transformers.py` | `GroupMedianImputer`, `ThresholdFeatureEngineer`, `ColumnSelector` | scikit-learn compatible preprocessing steps (§6) |
| `pipeline.py` | `build_preprocessing_pipeline(feature_set)`, `resolve_feature_columns()` | impute → engineer → select for a named set or explicit column list |
| `baselines.py` | `ThresholdRuleClassifier` | `temperature > 90 OR vibration_abs > 80`; no `predict_proba` |
| `models.py` | `build_estimator()`, `build_model_pipeline()`, `is_probabilistic()` | Full model pipelines from config, with optional `params` overrides; `clone`-able |
| `metrics.py` | `evaluate_model()`, `positive_scores()`, `score_metrics()`, `operating_point_metrics()` | PR-AUC, ROC-AUC, precision, recall, F1, confusion counts, alert rate |
| `training.py` | `run_initial_experiments()`, `train_model()`, `evaluate_trained()`, `experiment_plan()`, `TrainedModel` | Fits on training only; returns the results table **and** the fitted pipelines keyed by `(model, feature_set)` |
| `run_training.py` | `main()` | Command line: `python -m src.modelling.run_training [--config file]` |
| `plots.py` | `plot_initial_comparison()` | Initial comparison figure |
| `evaluation.py` | `candidate_feature_sets()`, `train_candidate_feature_sets()` | Trains extra feature sets (D) the same way as the initial experiment |
| `importance.py` | `run_permutation_importance()`, `raw_input_importance()`, `model_input_importance()`, `split_fitted_pipeline()`, `model_input_frame()` | Permutation importance at the raw-input and model-input levels |
| `tuning.py` | `tune_model()`, `cross_validate_config()`, `make_time_series_cv()`, `search_space()`, `check_chronological()` | Chronological hyperparameter search on the training split |
| `diagnostics.py` | `outcome_labels()`, `sensor_region()`, `outcome_by_region()` | TP/FP/FN/TN labelling and error analysis by sensor region |
| `final_model.py` | `build_final_pipeline()`, `final_settings()`, `save_final_model()`, `load_final_model()`, `predict_alerts()` | Build, save, load and apply the frozen final model |

### 8.1 How the code is reused

Each stage builds on the previous one instead of re-implementing it:

- **One pipeline builder.** Training, importance, tuning and the final model all call `build_model_pipeline()`, so
  every model gets identical training-only preprocessing. `build_final_pipeline()` is that builder with the frozen
  settings.
- **One metric function.** `evaluate_model()` is used for the initial comparison, tuned-vs-original tables and the
  test evaluation, with the threshold passed in.
- **Fitted pipelines are returned, not discarded.** Permutation importance and error analysis use the pipelines
  returned by `run_initial_experiments()` and `train_candidate_feature_sets()`.
- **Tuning uses standard parameter names.** The estimator step is always named `model`, so search spaces use
  `model__<param>` and work with `set_params` and `GridSearchCV` / `RandomizedSearchCV`.
- **Behaviour changes through the config, not the code.** Model defaults, search spaces, thresholds, feature sets,
  output paths and the frozen final model all live in `config/modelling.yaml`.

```python
from src.modelling.config import load_config
from src.modelling.data import prepare_datasets
from src.modelling.models import build_model_pipeline
from src.modelling.metrics import evaluate_model, positive_scores
from src.modelling.training import run_initial_experiments

config = load_config()
data = prepare_datasets(config)                     # X_train / X_val / X_test, y_*

# All initial pipelines, fitted on train only, keyed by (model, feature set)
results, trained = run_initial_experiments(data.X_train, data.y_train, data.X_val, data.y_val, config)
hgb_b = trained[("hist_gradient_boosting", "B")].pipeline

# One model with overridden hyperparameters
pipe = build_model_pipeline("random_forest", "D", config, params={"max_depth": 5, "min_samples_leaf": 20})
pipe.fit(data.X_train, data.y_train)
evaluate_model(pipe, data.X_val, data.y_val, threshold=0.5)
val_scores = positive_scores(pipe, data.X_val)      # None for the threshold rule
```

```python
from src.modelling.final_model import load_final_model, predict_alerts

# Run the pipeline first. Refuses a different scikit-learn version.
pipeline, metadata = load_final_model("outputs/final_model.joblib", "outputs/run_metadata.json")
alerts = predict_alerts(pipeline, new_readings, metadata["decision_threshold"])
# new_readings needs metadata["required_input_columns"]; temperature may be missing.
# Returns maintenance_probability and maintenance_alert (0/1).
```

Run this from the repository root. Without arguments, `load_final_model()` looks in `saved_model/`, where the model file is
not committed. The first example fits models in memory and writes no files.

**Rules for reuse:** fit on `data.X_train` only; use validation for comparison and threshold choice; build pipelines
with the provided builders; change behaviour through the config or `params=`.

## 9. Configuration (`config/modelling.yaml`)

| Section | Content |
|---|---|
| `paths` | Raw, cleaned and feature-engineered CSV locations |
| `columns` | Target, timestamp, split, group, imputed column, missing indicator, model inputs, leakage columns, stored engineered columns |
| `splits`, `split_boundaries` | Split labels; cumulative split fractions 0.70 / 0.85 |
| `thresholds` | 90.0 / 80.0 (frozen) |
| `feature_sets` | A, B, C (must match the notebook) |
| `random_state` | 42 |
| `models`, `baselines`, `experiment` | Untuned model settings, baselines, initial experiment plan, provisional 0.5 threshold, output paths |
| `evaluation` | Candidate feature set D |
| `tuning` | Feature set, scoring, `TimeSeriesSplit` settings, search spaces, outputs |
| `final_model` | Frozen model, feature set, parameters, decision threshold 0.7463, tie margin, artefact paths |
| `importance` | Scoring, 20 repeats, outputs |

## 10. Environment and reproduction

**Dependencies:** `requirements.txt` pins every direct dependency, including `scikit-learn==1.9.1` (group decision). The
notebooks read that line and stop if a different scikit-learn version is installed. Results were produced with
Python 3.14.2; the Docker image uses Python 3.11 (`python:3.11-slim`).

```bash
pip install -r requirements.txt
./run.sh                 # 1. raw CSV -> data/*.csv -> outputs/ (same as: python -m src.run_pipeline)
python -m pytest         # 2. tests; many need the CSVs from step 1
```

With Docker: `docker compose run --rm --build pipeline` (results in `outputs/`), or `docker compose up --build` for JupyterLab.

| Pipeline output (git-ignored) | Content |
|---|---|
| `data/cleaned_machine_readings.csv`, `data/data_cleaning_output.txt`, `data/feature_engineered_machine_readings.csv` | Intermediate data. In the Docker pipeline these stay inside the container |
| `outputs/final_model.joblib` | Fitted pipeline (preprocessing + model) |
| `outputs/validation_predictions.csv` | Probability and alert for each validation reading |
| `outputs/run_metadata.json` | Settings, data and validation metrics of the run |

**Safeguards.** Before writing anything, the pipeline refuses to run if a setting of the frozen model has changed, if
scikit-learn is not the recorded version, or if an output would overwrite the raw data, land in a protected folder
(`docs/`, `saved_model/`, `src/`, `tests/`, `config/`, `notebooks/`) or sit directly in the project root (`README.md`, root
notebooks). If a run fails, the previous files in `outputs/` are kept.

**Historical records: do not re-run.** Notebooks 02 and 04–06 and `src/modelling/run_training.py` produced the committed
results. By default, 04–06 and `run_training` overwrite them; notebook 05 also repeats tuning, and notebooks 02 and 06
repeat test-set checks.

Results are reproducible with `random_state = 42`; only fit times change between runs.

**Saved model and pyarrow.** The project does not need pyarrow, so it is not in `requirements.txt`. When pyarrow happens
to be installed, pandas 3 stores column labels as pyarrow strings. `GroupMedianImputer` keeps its medians as pandas
objects with such labels, so a model saved there would fail to load elsewhere with `No module named 'pyarrow'`.
`src/run_pipeline.py` prevents this by using plain Python strings while it trains and saves. Checked on Python 3.11: the
pipeline's model has the same settings and the recorded validation metrics.

## 11. Automated tests

`python -m pytest` runs 343 tests: 141 from the modelling stages, 37 for cleaning and feature engineering, 109 for
the training pipeline and 56 for the experiments. In the last full check, 339 ran and all passed, on Windows and in Docker; the 4 left out
(in `test_tuning.py`) repeat small tuning or cross-validation runs. Tests that need `data/feature_engineered_machine_readings.csv` are **skipped**, not failed, if it is
missing, so on a fresh clone **run the pipeline first** and check the summary line for skips. The Docker pipeline keeps
that CSV inside its own container, so it does not prepare a local test run; to test in Docker:

```bash
docker compose run --rm --build pipeline sh -c "python -m src.run_pipeline && python -m pytest"
```

| Test file | Tests | Covers |
|---|---|---|
| `test_cleaning.py` | 16 | Cleaning rules, day-first timestamps, full-dataset results, file output, no overwriting of the input |
| `test_feature_engineering.py` | 21 | Formulas and counts match the notebook, split sizes and order, invalid config or input rejected, command line |
| `test_run_pipeline.py` | 109 | Full run on synthetic data, frozen settings, training-only fit, no test scoring, historical records and project files protected, failed runs keep earlier outputs, `run.sh` |
| `test_experiments.py` | 16 | Candidates judged against the frozen model, adoption rule, threshold metrics, output folders never overwritten, test rows cannot affect the experiments |
| `test_recheck_experiment.py` | 14 | Re-check calculations, documented results, wrong predictions and unsafe output folders refused |
| `test_temporal_features.py` | 26 | Lag and rolling values, no future readings, machines never mixed, row order, missing values, boundaries |
| `test_data.py` | 13 | Split sizes, chronological order, NaN restoration, X/y exclusions |
| `test_group_median_imputer.py` | 17 | Training-only medians, fallbacks, no state change during `transform`, input validation |
| `test_threshold_feature_engineer.py` | 10 | Exact formulas, strict `>` at the boundary, statelessness, refusal of NaN |
| `test_preprocessing_pipeline.py` | 23 | Features equal the CSV on all rows; feature sets equal the notebook; validation/test cannot influence the fit |
| `test_baselines.py` | 8 | Rule logic, no `predict_proba`, rule matches the notebook flags, dummy behaviour |
| `test_models.py` | 18 | Model settings, scaling only for LR, correct feature set per model, reproducibility, `clone`/`set_params` |
| `test_metrics.py` | 6 | Hand-checked metric values, zero-division handling |
| `test_training.py` | 8 | Experiment plan, train/validation rows only, preprocessing fitted on train only |
| `test_run_training.py` | 2 | The command writes its outputs and never touches the test split |
| `test_importance.py` | 13 | Pipeline's own classifier, column order, reproduced probabilities, unused inputs score 0, reproducibility |
| `test_evaluation.py` | 5 | Set D's columns, leakage rejection, each model gets exactly D, output format |
| `test_tuning.py` | 8 | Folds chronological and inside the training split, preprocessing refitted in every fold, search spaces, refitted best pipeline, reproducibility |
| `test_diagnostics.py` | 4 | Outcome labels, strict-threshold sensor regions, refusal of missing temperature |
| `test_final_model.py` | 6 | Frozen settings, invalid threshold rejected, full preprocessing in the pipeline, alert threshold, save/load round trip, scikit-learn version check |

## 12. Git workflow and branch history

**Agreed conventions:** one branch per feature; never develop directly on `main` (fetch and `git pull --ff-only`
before branching); small Conventional Commits (`feat`, `fix`, `docs`, `test`, `chore`, `refactor`); push branches and
open a pull request into `main` with test results; never merge without group approval; never rewrite pushed history;
run `python -m pytest` before every push; never commit data or model binaries.

| Branch | How it reached `main` |
|---|---|
| `feature/week7-modeling-foundation` | PR #8 |
| `feature/week7-model-training` | PR #10 (into the foundation branch), then PR #11 into `main`; PR #9 was closed unmerged |
| `feature/week7-model-evaluation`, `feature/week7-model-tuning` | PR #12, remaining tuning commits in PR #13 |
| `feature/week7-final-model` | PR #13 (`0b70103`) |
| `feature/data-cleaning-feature-engineering` | PR #16 (`82307cb`) |
| Dependencies and documentation | PR #17 (`d50cb65`) |
| `feature/training-pipeline` | PR #18 (`4a8ea12`), safeguards in PR #19 (`a6320c2`) |
| `feature/docker-integration` | PR #20 (`9838651`) |

Lesson from PRs #9–#11: always check that a PR's base is `main` before merging. The handover of 30 Nov 2026 recorded
that PRs #8–#13 had no GitHub review on record and that a post-merge code review was still open.

## 13. Source documents

This document and [model_evaluation.md](model_evaluation.md) consolidate:

| Document | Main content |
|---|---|
| [feature_engineering_report.md](feature_engineering_report.md) | Threshold analysis, engineered features, correlations, feature sets |
| [modelling_data_pipeline.md](modelling_data_pipeline.md) | Leakage-safe loading, imputation and preprocessing |
| [model_training.md](model_training.md) | Baselines and untuned models |
| [final_model.md](final_model.md) | Final model, threshold and test evaluation |
| [week7_branch_handoff.md](week7_branch_handoff.md) | Branch history, Git workflow, checklists |

**Corrections made during consolidation:**

- Vibration is in **mm/s** (Problem Statement); earlier documents called the unit unconfirmed. The sign convention
  is still unexplained.
- The test split was used at **two** evaluation points (threshold rule in feature engineering, final model in Stage 4),
  not once. Earlier wording such as "before any code touched the test split" is corrected in §3.
- Tuning, evaluation and the final model are complete; earlier "not yet done" statements are out of date.
