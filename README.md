# Machine Maintenance Prediction (EGT309)

Predicts whether an industrial machine needs maintenance (`maintenance_required`: 0 = no, 1 = yes) from its sensor
readings, so that an alert system can warn the maintenance team before an unscheduled failure.

**Result:** every alert the final model raised on the test period was correct (precision 1.000), and it caught about 40% of the
maintenance cases (recall 0.404). See [Results](#results).

## Group

**Group name:** Git Rebase

| Member | GitHub | `.py` files committed (from Git history) |
|---|---|---|
| Kwek Na Yi | kwek-na-yi | `src/clean_machine_readings.py`, and in `src/modelling/`: `config.py`, `data.py`, `transformers.py`, `pipeline.py`, `baselines.py`, `models.py`, `metrics.py`, `training.py`, `run_training.py`, `plots.py` |
| Chew Wen Yu | wwenyuu-23 | `src/run_pipeline.py`, and in `src/modelling/`: `importance.py`, `evaluation.py`, `tuning.py`, `src/feature_engineering.py`, `diagnostics.py`, `final_model.py`. Also the timestamp fix in `src/clean_machine_readings.py` |

**AI assistance:** we used Claude (Anthropic) in this project. Committing a file does not mean that its author wrote it without AI. At Kwek Na
Yi's request, Claude:

- wrote `src/feature_engineering.py` and its tests;
- wrote the experiment code (`src/run_experiments.py`, `src/recheck_experiment.py`, `src/modelling/experiments.py` and
  `src/modelling/temporal_features.py`), its tests and both experiment reports;
- refactored `src/clean_machine_readings.py` and wrote its tests;
- added safeguards and tests for `src/run_pipeline.py`;
- drafted much of this README and edited the other documentation.

Any other AI use is stated in each member's GenAI declaration.

## How to run

### Run the pipeline

**With Docker** (nothing else to install):

```bash
docker compose run --rm --build pipeline
```

**Without Docker** (Python 3.11 or newer; on Windows, use Git Bash):

```bash
pip install -r requirements.txt
./run.sh
```

In PowerShell, replace `./run.sh` with `python -m src.run_pipeline`.

The pipeline cleans the raw data, engineers the features, trains the final model on the training data and evaluates it on
the validation data. Expect `PR-AUC 0.6232, precision 1.000, recall 0.411, F1 0.582`. Results appear in `outputs/`:

| File | Content |
|---|---|
| `final_model.joblib` | Trained model, including all preprocessing |
| `validation_predictions.csv` | Maintenance probability and alert for each validation reading |
| `run_metadata.json` | Settings, data and validation metrics of the run |

Settings are in [config/modelling.yaml](config/modelling.yaml). Those of the final model are frozen: the pipeline stops with a
clear message if one is changed. It never evaluates the test data and never changes `docs/` or `saved_model/`.

### Start the Docker development environment

```bash
docker compose up --build
```

Then open JupyterLab at http://127.0.0.1:8888. Edits in the container appear in your project folder. Press Ctrl+C to stop.

> **Do not re-run the notebooks marked as historical** in [Project structure](#project-structure). They can overwrite recorded
> results, and notebook 06 repeats the test evaluation.

### Run the tests

Run the pipeline **without Docker first**: many tests need `data/feature_engineered_machine_readings.csv`, which it generates.

```bash
./run.sh                 # 1. generate the data
python -m pytest         # 2. run the tests
```

There are **343 tests**. In our last full check, 339 ran and all passed, on Windows and in Docker; we left out 4 that repeat small tuning or
cross-validation runs. Without the generated data, many tests are skipped rather than failed, so check the summary line. To do both steps in
Docker:

```bash
docker compose run --rm --build pipeline sh -c "python -m src.run_pipeline && python -m pytest"
```

### Use the trained model

Run the pipeline first, then from the project folder:

```python
from src.modelling.final_model import load_final_model, predict_alerts

pipeline, metadata = load_final_model("outputs/final_model.joblib", "outputs/run_metadata.json")
alerts = predict_alerts(pipeline, new_readings, metadata["decision_threshold"])
```

`new_readings` is a DataFrame with the columns in `metadata["required_input_columns"]`; temperature may be missing. The result
has a `maintenance_probability` and a `maintenance_alert` (0/1) for each reading. Loading needs scikit-learn 1.9.1.

## Data

[data/proj_machine_readings.csv](data/proj_machine_readings.csv): 100,000 readings from 50 machines, one per minute, from 1 Jan to
11 Mar 2025.

**Cleaning:** 14,000 missing temperatures (14%) are flagged and filled with each machine's median. Day-first timestamps
are parsed explicitly. Negative vibration is kept, and its size is added as `vibration_abs`. Outliers are kept because they may be
real faults.

The data is split by time, so the model is always evaluated on readings later than those it learned from:

| Split | Rows | Period (2025) | Used for |
|---|---|---|---|
| Train | 70,000 | 1 Jan – 18 Feb | Training and tuning |
| Validation | 15,000 | 18 Feb – 1 Mar | Choosing the model, features and alert threshold |
| Test | 15,000 | 1 Mar – 11 Mar | Final checks |

## Key EDA findings

Full analysis: [eda.ipynb](eda.ipynb).

| Finding | What we did |
|---|---|
| **The target is imbalanced:** only 19.7% of readings need maintenance | Used class weights, and PR-AUC instead of accuracy |
| **Five derived columns give away the answer:** together, `machine_status`, `anomaly_flag`, `predicted_remaining_life`, `failure_type` and `downtime_risk` reproduce the target on every row | Never used them as model inputs |
| **Temperature and vibration have sharp limits:** every reading above 90 °C or 80 mm/s needs maintenance, which covers 40.6% of cases | Engineered features around these limits |
| **The other 59.4% of cases look normal on every sensor** | Expected limited recall |
| **Humidity, pressure and energy consumption show almost no signal** | Left them out of the final model |
| **No pattern by machine or time** | Did not use machine ID or time as features |

## Engineered features

| Feature | Definition | Why | In final model |
|---|---|---|---|
| `vibration_abs` | Size of `vibration`, ignoring its sign | The size relates more strongly to maintenance than the signed value (correlation 0.11 vs 0.05) | Yes |
| `high_temperature` | 1 if temperature > 90 °C | Captures the jump in risk at 90 °C | Yes |
| `high_vibration` | 1 if `vibration_abs` > 80 mm/s | Captures the jump in risk at 80 mm/s | Yes |
| `temperature_excess` | Degrees above 90 °C, otherwise 0 | Tested whether the amount above the limit matters | No |
| `vibration_excess` | mm/s above 80, otherwise 0 | Same for vibration | No |
| `combined_sensor_risk` | 1 if both limits are exceeded | Tested whether both together matter | No |

The EDA suggested the limits; we then confirmed them using training and validation data only. The last three features added nothing
(measured by permutation importance on validation data), so the final model uses four inputs, **feature set D**: `temperature`,
`vibration_abs`, `high_temperature` and `high_vibration`.

## Choice of models and tuning

We trained three models of different kinds and compared them with simple baselines, including the rule
`temperature > 90 OR vibration_abs > 80`.

| Model | Why we chose it | Validation PR-AUC, untuned | Tuned |
|---|---|---|---|
| Logistic Regression | Simple and easy to interpret | 0.6013 | 0.6012 |
| Random Forest | Learns limits and combinations of sensors by itself | 0.6046 | 0.6217 |
| **HistGradientBoosting (final)** | Usually strong and fast on tabular data | 0.6183 | **0.6232** |

A model with no skill would score about 0.20.

**Tuning:** grid search for Logistic Regression, which has few options, and randomized search for the other two, where trying
every combination would be slow. We used `TimeSeriesSplit` (5 folds) on the training data because ordinary cross-validation would
train on later readings and test on earlier ones. Tuning mainly cured Random Forest's overfitting: its training PR-AUC fell from
1.00 to 0.62 while its validation score rose.

**Final choice:** the top two models differ by less than 0.005, which our selection rule treats as a tie, so we took the simpler
and faster HistGradientBoosting. Its settings are `learning_rate=0.05`, `max_iter=100`, `max_leaf_nodes=15`,
`min_samples_leaf=100` and `class_weight="balanced"`. It raises an alert when the maintenance probability is at least **0.7463**, the
threshold that gave the best validation F1.

## Choice of metrics

| Metric | Why it matters here |
|---|---|
| **PR-AUC (main)** | Measures how well the model finds the rare maintenance cases, across all thresholds |
| **Precision** | Share of alerts that are correct; low precision means wasted inspections |
| **Recall** | Share of maintenance cases caught; low recall means unexpected failures |
| **F1** | Balances precision and recall; used to choose the alert threshold |

We do not use accuracy: always predicting "no maintenance" would score 80% and catch nothing.

## Results

| Metric | Validation | Test |
|---|---|---|
| PR-AUC | 0.6232 | **0.6158** |
| Precision | 1.000 | **1.000** |
| Recall | 0.4107 | **0.4040** |
| F1 | 0.5822 | **0.5755** |
| Correct alerts / false alarms / missed cases | 1,239 / 0 / 1,778 | **1,183 / 0 / 1,745** |

- **The model holds up on later data:** test scores are within 0.01 of validation.
- **At this threshold, its alerts match the simple rule exactly.** What the model adds is a probability for each reading, which
  lets the team choose a lower threshold to catch more cases, at the cost of more false alarms.

These are recorded results. The final model was evaluated on the test data once, after its settings were frozen. The test data had
also been used earlier, during feature engineering, for one check of the simple rule. Neither check changed any decision.

## Experiments after the final model

Neither experiment changed the final model or its threshold, and neither scored the test data.

- **New features (measured on validation):** one of 16 alternatives passed our adoption rule (PR-AUC 0.6300 against 0.6232), but its gain looked
  partly like chance and it caught no more cases at our threshold, so we kept the final model. [Report](docs/feature_experiments.md)
- **Re-checking missing temperatures (estimated, not measured):** recall might rise from 0.41 to about 0.45 if the original reading could be recovered. A new
  reading taken later would help little, because overheating in this data does not last, so we do not recommend routine re-checks.
  [Report](docs/temperature_recheck_experiment.md)

## Limitations and recommendations

- **About 60% of maintenance cases are missed** because their sensors look normal. Use the alerts alongside regular maintenance, not
  instead of it.
- **Readings with a missing temperature can't trigger a temperature alert,** because the filled-in value is about 75 °C. Make the sensors more
  reliable, for example with a backup temperature sensor, rather than re-checking readings afterwards
  ([why](#experiments-after-the-final-model)).
- **The 90 °C and 80 mm/s limits come from this dataset,** not from the manufacturer, and negative vibration is unexplained. Confirm both
  with engineers.
- **F1 treats a missed failure and a false alarm as equally costly.** Agree the real costs with the maintenance team before changing the
  threshold.
- **The test covers only 10 days on the same 50 machines.** Re-check on newer data before relying on 100% precision.

## Project structure

```
├── data/                          raw dataset (generated CSVs are not committed)
├── src/
│   ├── run_pipeline.py            runs the whole pipeline
│   ├── clean_machine_readings.py  data cleaning
│   ├── feature_engineering.py     engineered features and time-based split
│   ├── run_experiments.py, recheck_experiment.py  experiments, separate from the pipeline
│   └── modelling/                 preprocessing, models, tuning, evaluation
├── config/modelling.yaml          all settings
├── outputs/                       pipeline results (created when you run it, not committed)
├── tests/                         automated tests
├── eda.ipynb                      exploratory data analysis
├── 02_feature_engineering.ipynb   historical: how the limits and features were chosen
├── notebooks/                     historical: feature importance (04), tuning (05), final model and test (06)
├── docs/                          documentation; results/ and figures/ are historical records
├── saved_model/                   historical: metadata of the evaluated final model
├── run.sh                         runs the pipeline without Docker
├── Dockerfile, docker-compose.yml
└── requirements.txt
```

"Historical" files are evidence of how the results were obtained. Read them, but do not re-run or overwrite them. The same applies to
`src/modelling/run_training.py`, which by default overwrites the recorded model comparison.

## Further documentation

- [docs/technical_documentation.md](docs/technical_documentation.md): data preparation, leakage prevention and code structure
- [docs/model_evaluation.md](docs/model_evaluation.md): model comparison, tuning, error analysis and test results
- [docs/feature_experiments.md](docs/feature_experiments.md) and
  [docs/temperature_recheck_experiment.md](docs/temperature_recheck_experiment.md): experiments after the final model
- [docs/Problem Statement.pdf](docs/Problem%20Statement.pdf): assignment brief

Earlier reports in `docs/` are kept for reference.
