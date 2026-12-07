# Machine Maintenance Prediction (EGT309)

Predicts whether an industrial machine needs maintenance (`maintenance_required`: 0 = no, 1 = yes) from its sensor
readings, so that an alert system can warn the maintenance team before an unscheduled failure.

The project goes from raw data to a frozen, saved model:

```
raw CSV ─► cleaning ─► EDA ─► feature engineering ─► leakage-safe pipeline ─► baselines + 3 models
        ─► permutation importance ─► tuning ─► final model + threshold (frozen) ─► one-time test evaluation
```

## Headline result

The final model is a tuned **HistGradientBoostingClassifier** on feature set **D**. It raises an alert when
P(maintenance) ≥ **0.7463**. It was evaluated **once** on the test split (1–11 Mar 2025, 15,000 readings), after the
model and threshold had been frozen:

| Metric | Validation | **Test** |
|---|---|---|
| PR-AUC (no-skill ≈ 0.195) | 0.6232 | **0.6158** |
| ROC-AUC | 0.729 | **0.730** |
| Precision | 1.000 | **1.000** |
| Recall | 0.411 | **0.404** |
| F1 | 0.582 | **0.576** |
| TP / FP / FN / TN | 1,239 / 0 / 1,778 / 11,983 | **1,183 / 0 / 1,745 / 12,072** |

- **Every test alert was correct (0 false alarms),** and about 40% of maintenance cases were caught.
- **Validation and test scores agree** (all differences < 0.01), so the model holds up on the later period.
- **At this threshold the alerts are identical to the simple rule** `temperature > 90 OR vibration_abs > 80`. The
  model's added value is its probability ranking, which matters if the team chooses a lower threshold to catch more
  cases (see [docs/final_model.md](docs/final_model.md) §3 for the trade-off).

## Dataset

| Item | Value |
|---|---|
| Source | [data/proj_machine_readings.csv](data/proj_machine_readings.csv) |
| Size | 100,000 readings, 50 machines, one reading per minute across the fleet |
| Period | 1 Jan 2025 – 11 Mar 2025 |
| Target balance | 80.3% no maintenance / 19.7% maintenance (about 4 : 1) |
| Sensors used | `temperature` (14,000 missing), `vibration`, `humidity`, `pressure`, `energy_consumption` |
| Leakage columns (never used as inputs) | `machine_status`, `anomaly_flag`, `predicted_remaining_life`, `failure_type`, `downtime_risk` |

The leakage columns are derived from the same information as the target, so a model using them would look perfect
but be useless in practice.

**Chronological split** (no shuffling, so the model is always tested on later data than it was trained on):

| Split | Rows | Period | Used for |
|---|---|---|---|
| Train | 70,000 | 1 Jan – 18 Feb | fitting models, imputation and cross-validation |
| Validation | 15,000 | 18 Feb – 1 Mar | comparing models, choosing the final model and threshold |
| Test | 15,000 | 1 Mar – 11 Mar | one final evaluation only, after everything was frozen |

## Project stages

| Stage | What was done | Where |
|---|---|---|
| Data cleaning | Fixed day-first timestamps, flagged then imputed missing temperatures (per-machine median), added `vibration_abs` | [src/clean_machine_readings.py](src/clean_machine_readings.py) |
| EDA | Distributions, target balance, leakage columns, candidate thresholds | [eda.ipynb](eda.ipynb) |
| Feature engineering | Tested thresholds on train/validation (90 °C, vibration 80), built 5 engineered features and feature sets A/B/C | [02_feature_engineering.ipynb](02_feature_engineering.ipynb), [docs/feature_engineering_report.md](docs/feature_engineering_report.md) |
| Modelling pipeline | Leakage-safe preprocessing re-imputes temperature on training data only, inside a scikit-learn `Pipeline` | [docs/modelling_data_pipeline.md](docs/modelling_data_pipeline.md) |
| Initial training | 3 baselines + Logistic Regression, Random Forest, HistGradientBoosting × feature sets A/B/C | [docs/model_training.md](docs/model_training.md) |
| Feature importance | Permutation importance on validation; led to feature set D | [notebooks/04_model_evaluation.ipynb](notebooks/04_model_evaluation.ipynb), [docs/model_evaluation.md](docs/model_evaluation.md) |
| Tuning and evaluation | `TimeSeriesSplit` (5 folds) on the training split, PR curves, confusion matrices, overfitting and error analysis | [notebooks/05_model_tuning_evaluation.ipynb](notebooks/05_model_tuning_evaluation.ipynb), [docs/model_evaluation.md](docs/model_evaluation.md) |
| Final model | Model and threshold chosen on validation, frozen, then tested once and saved | [notebooks/06_final_model.ipynb](notebooks/06_final_model.ipynb), [docs/final_model.md](docs/final_model.md) |

### Feature sets

| Set | Columns |
|---|---|
| A | temperature, vibration_abs, humidity, pressure, energy_consumption (raw sensors) |
| B | temperature, vibration_abs, high_temperature, temperature_excess, high_vibration, vibration_excess, combined_sensor_risk |
| C | B without combined_sensor_risk |
| **D (final)** | **temperature, vibration_abs, high_temperature, high_vibration** |

Humidity, pressure and energy consumption added nothing in permutation importance, and three engineered features
were redundant, so the group chose the smaller set D.

### Model comparison (validation PR-AUC, feature set D)

| Model | Original | Tuned |
|---|---|---|
| Logistic Regression | 0.6013 | 0.6012 |
| Random Forest | 0.6046 | 0.6217 |
| **HistGradientBoosting** | 0.6183 | **0.6232** |
| No-skill baseline | 0.201 | – |

Tuning mainly fixed Random Forest's overfitting: training PR-AUC dropped from about 1.00 to 0.62. Gradient Boosting
and Random Forest finished within 0.005 of each other, which the selection rule treats as a tie, so the simpler,
faster Gradient Boosting model was chosen.

### Final model settings

```python
HistGradientBoostingClassifier(
    learning_rate=0.05, max_iter=100, max_leaf_nodes=15, min_samples_leaf=100,
    class_weight="balanced", early_stopping=False, random_state=42,
)
```

Pipeline: `impute` (per-machine training medians) → `engineer` (temperature > 90, vibration_abs > 80) → `select`
(set D) → `model`. Decision threshold: **0.7463**, chosen by maximising validation F1.

## Repository layout

```
├── data/proj_machine_readings.csv     raw data (generated CSVs are git-ignored)
├── eda.ipynb                          exploratory data analysis
├── 02_feature_engineering.ipynb       thresholds, engineered features, chronological split
├── notebooks/
│   ├── 04_model_evaluation.ipynb      permutation importance, feature set D
│   ├── 05_model_tuning_evaluation.ipynb  tuning, PR curves, error analysis
│   └── 06_final_model.ipynb           final model, threshold, test evaluation, saving
├── src/
│   ├── clean_machine_readings.py      data cleaning script
│   └── modelling/                     reusable modelling package (data, pipeline, models, metrics, tuning, …)
├── config/modelling.yaml              every setting: paths, columns, thresholds, feature sets, models, final model
├── saved_model/                       model_metadata.json (committed); final_model.joblib (git-ignored)
├── docs/                              reports, results CSVs and figures
├── tests/                             pytest suite
├── Dockerfile, docker-compose.yml     JupyterLab development environment
└── requirements.txt
```

## Getting started

### 1. Install

Python 3.11 or newer is required (scikit-learn is pinned to **1.9.1**).

```powershell
git clone <repository-url>
cd Git-Rebase
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Or with Docker, which starts JupyterLab at http://127.0.0.1:8888:

```powershell
docker compose up --build
```

### 2. Regenerate the data

The cleaned and feature-engineered CSVs are git-ignored, so on a fresh clone run:

```powershell
python src/clean_machine_readings.py      # -> data/cleaned_machine_readings.csv
jupyter nbconvert --to notebook --execute --inplace 02_feature_engineering.ipynb
                                          # -> data/feature_engineered_machine_readings.csv
```

### 3. Reproduce the results

```powershell
python -m src.modelling.run_training      # initial models (about 40 s)
jupyter nbconvert --to notebook --execute notebooks/04_model_evaluation.ipynb
jupyter nbconvert --to notebook --execute notebooks/05_model_tuning_evaluation.ipynb
jupyter nbconvert --to notebook --execute notebooks/06_final_model.ipynb   # also saves final_model.joblib
```

Results are reproducible: every model uses `random_state=42`.

### 4. Run the tests

```powershell
python -m pytest
```

The full suite has 141 tests. Tests that need the generated data CSV are **skipped**, not failed, if it is missing.
Check the summary line for skips.

## Using the saved model

Run `notebooks/06_final_model.ipynb` first to create `saved_model/final_model.joblib`. Then:

```python
from src.modelling.final_model import load_final_model, predict_alerts

pipeline, metadata = load_final_model()   # refuses a different scikit-learn version
alerts = predict_alerts(pipeline, new_readings, metadata["decision_threshold"])
# new_readings needs: machine_id, temperature (may be missing), vibration, vibration_abs,
#                     humidity, pressure, energy_consumption, temperature_missing
# returns maintenance_probability and maintenance_alert (0/1)
```

## How leakage was avoided

- **No leakage columns in the inputs.** `load_config()` rejects them if they appear in a feature set.
- **Training-only imputation.** The cleaning script imputes with full-data medians, so the modelling code puts those
  values back to missing and re-imputes inside the pipeline using training data only.
- **Chronological validation.** Tuning uses `TimeSeriesSplit` within the training split; nothing is shuffled.
- **Test split used once.** The final model and threshold were frozen in commit `7b4766a` before any code touched
  the test split. A test checks that the training command never reads the test split.

## Limitations

1. **About 60% of maintenance cases are missed.** Their sensor readings look normal; their labels come from
   information the sensors don't capture.
2. **At the chosen threshold the model adds nothing over the simple rule.** Its value lies in lower thresholds.
3. **Imputed temperatures (about 75 °C) can never trigger an alert.**
4. **The 90 °C / 80 thresholds are data-driven,** not engineering limits, and the vibration unit is unconfirmed.
5. **F1 weighs misses and false alarms equally.** The real cost ratio should come from the maintenance team.
6. **The test period is short:** 10 days on the same 50 machines.

## Recommendations

- Use the model as a **high-confidence alert**, not the only safeguard.
- Agree with the maintenance team how costly a missed failure is compared with an inspection. If misses cost much
  more, choose a lower threshold from [docs/final_model.md](docs/final_model.md) §3.
- Improve the data: fewer missing temperatures, confirmed vibration units, and access to the signals behind the
  failure labels.

## Further documentation

| Document | Content |
|---|---|
| [docs/Problem Statement.pdf](docs/Problem%20Statement.pdf) | Assignment brief |
| [docs/feature_engineering_report.md](docs/feature_engineering_report.md) | Threshold analysis and engineered features |
| [docs/modelling_data_pipeline.md](docs/modelling_data_pipeline.md) | Leakage-safe preprocessing |
| [docs/model_training.md](docs/model_training.md) | Baselines and initial models |
| [docs/model_evaluation.md](docs/model_evaluation.md) | Permutation importance, tuning, error analysis |
| [docs/final_model.md](docs/final_model.md) | Final model, threshold and test evaluation |
| [docs/week7_branch_handoff.md](docs/week7_branch_handoff.md) | Branch history, Git workflow and checklist |
