# Initial Model Training (Week 7)

> **Historical document, kept for reference.** Do not follow its run commands: they can repeat recorded evaluations or
> overwrite recorded results. See the [README](../README.md) for how to run the project, and
> [technical_documentation.md](technical_documentation.md) and [model_evaluation.md](model_evaluation.md) for the current text.

This branch (`feature/week7-model-training`) trains three baselines and three models on feature sets A, B and C using
the leakage-safe foundation from `feature/week7-modeling-foundation`. It records training and validation metrics.

> **Scope:** untuned models, train and validation splits only. **No** hyperparameter tuning, final model selection,
> decision-threshold choice or test-set evaluation happens here. Those belong to the evaluation and final-model
> branches.

## 1. How to run

From the repository root, with `data/feature_engineered_machine_readings.csv` present (see
`docs/modelling_data_pipeline.md` §4):

```bash
python -m src.modelling.run_training      # about 40 s on the development machine
python -m pytest                          # full test suite
```

Outputs, as configured under `experiment.outputs` in `config/modelling.yaml`:

| File | Content |
|---|---|
| `docs/results/initial_model_comparison.csv` | One row per model × feature set × split (24 rows): all metrics, confusion-matrix counts, fit time |
| `docs/figures/initial_model_comparison.png` | Validation PR-AUC, train vs validation PR-AUC, and validation precision vs recall with the threshold rule |

Metrics are identical when rerun (fixed `random_state: 42`). Only `fit_seconds` changes between runs.

## 2. New modules

| File | Purpose | Reuse by later branches |
|---|---|---|
| `src/modelling/baselines.py` | `ThresholdRuleClassifier`: `temperature > 90 OR vibration_abs > 80`, with no `predict_proba` | Baseline in every comparison |
| `src/modelling/models.py` | `build_estimator(name, config, params)` and `build_model_pipeline(name, feature_set, config, params)`: impute → engineer → select → [scale] → `model` | Tuning passes `params` or uses `model__<param>` with `set_params`; pipelines are `clone`-able |
| `src/modelling/metrics.py` | `evaluate_model(model, X, y, threshold)`: PR-AUC, ROC-AUC, precision, recall, F1, confusion matrix, alert rate | Evaluation branch extends it; threshold tuning passes its own threshold |
| `src/modelling/training.py` | `train_model()`, `run_initial_experiments(X_train, y_train, X_val, y_val)`. Returns the results table **and** the fitted pipelines keyed by `(model, feature_set)`. | Permutation importance and error analysis can use the fitted pipelines directly |
| `src/modelling/plots.py` | `plot_initial_comparison()` | Figure style reusable for later plots |
| `src/modelling/run_training.py` | Command-line entry point | Template for later commands |

Model settings live in `config/modelling.yaml` under `models`, `baselines` and `experiment`.

## 3. Why these baselines

| Baseline | Why it's included |
|---|---|
| `DummyClassifier(strategy="prior")` | Always predicts "no maintenance". Shows what a model scores with no skill: PR-AUC equals the positive rate, recall is 0, and accuracy would still look high. This is why accuracy is not used. |
| `DummyClassifier(strategy="stratified")` | Random guesses at the training positive rate. A second no-skill reference with non-zero recall. |
| Threshold rule `temperature > 90 OR vibration_abs > 80` | The rule selected in the feature engineering notebook. It is the simplest serious alternative to a model, so any model must justify its extra complexity against it. It only gives hard predictions, so it is reported as a **single operating point** (precision, recall, F1, confusion matrix). It is **not** given an artificial probability score, so its PR-AUC and ROC-AUC are blank. |

The rule runs after the same train-fitted imputation as every model, and it only reads `temperature` and
`vibration_abs`. Its predictions match the notebook's `high_temperature OR high_vibration` flags on every training
and validation row; a test checks this.

## 4. Why these three models

| Model | Configuration (untuned) | Why it suits this data |
|---|---|---|
| Logistic Regression | `StandardScaler` → `C=1.0`, `class_weight="balanced"`, `max_iter=2000`, `solver="lbfgs"`. Regularisation via `C`, since `penalty` is deprecated from scikit-learn 1.8 (the project pins 1.9.1). | Interpretable linear baseline. It can't form a step at 90 °C from raw temperature on its own, so it shows most clearly whether the engineered threshold features add value. |
| Random Forest | 100 trees, unlimited depth, `max_features="sqrt"`, `class_weight="balanced_subsample"`, `n_jobs=-1`; no scaling | Learns thresholds and interactions natively and is robust to irrelevant features. Unlimited depth is the library default and is a candidate for tuning. |
| HistGradientBoosting | `learning_rate=0.1`, `max_iter=100`, `max_leaf_nodes=31`, `min_samples_leaf=20`, `class_weight="balanced"`, `early_stopping=False`; no scaling | Typically strong on tabular data and fast on 70,000 rows. Early stopping is off because it would carve a random internal validation split out of the training data and break the chronological design. |

Class imbalance (about 4:1) is handled with class weights only; there is no resampling. Every estimator with a
`random_state` uses 42.

## 5. Feature sets

The sets are taken unchanged from `02_feature_engineering.ipynb`, and a test reads them from the notebook to confirm.

| Set | Columns | Question it answers |
|---|---|---|
| A: original sensors | temperature, vibration_abs, humidity, pressure, energy_consumption | Baseline using raw sensors only |
| B: engineered sensors | temperature, vibration_abs, high_temperature, temperature_excess, high_vibration, vibration_excess, combined_sensor_risk | Do the threshold features help? (B vs A) |
| C: reduced sensors | B without combined_sensor_risk | Does the sparse interaction feature matter? (C vs B) |

## 6. Metrics recorded

| Metric | Type | Notes |
|---|---|---|
| PR-AUC (average precision) | Threshold-independent, from `predict_proba` | Main imbalance-aware metric; the no-skill level equals the positive rate |
| ROC-AUC | Threshold-independent | Reported for completeness; looks more optimistic than PR-AUC under imbalance |
| Precision, recall, F1 (class 1) | At an operating point | Probabilistic models: `probability >= 0.5`. Threshold rule: its own predictions. |
| Confusion matrix (`tn`, `fp`, `fn`, `tp`) and `alert_rate` | At the same operating point | `alert_rate` is the share of readings flagged |
| `fit_seconds` | Training time | Wall-clock time of `pipeline.fit` on the training split. Varies between runs and machines. |

**The 0.5 threshold is provisional.** It is a fixed, conventional cut-off used so that all probabilistic models are
compared the same way. It is **not** a tuned decision threshold. Choosing the operating threshold on validation is a
later task (final-model branch).

## 7. Initial results (validation split)

These are taken from `docs/results/initial_model_comparison.csv`. The validation split has 15,000 rows and 3,017
positives (20.1%). Every model was trained on the training split only.

> **Version note:** these results were regenerated with **scikit-learn 1.9.1**, the version pinned in
> `requirements.txt` by group decision, using the unchanged command `python -m src.modelling.run_training`. The
> first run used scikit-learn 1.8.0. Logistic Regression and the baselines are identical in both versions. The tree
> models differed by at most 0.0033 PR-AUC. The 1.8.0 numbers remain in the Git history (commit `5d55aa7`).

| Model | Set | PR-AUC | ROC-AUC | Precision @0.5 | Recall @0.5 | F1 @0.5 | FP | FN |
|---|---|---|---|---|---|---|---|---|
| Dummy (prior) | – | 0.2011 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0 | 3,017 |
| Dummy (stratified) | – | 0.2030 | 0.5055 | 0.2101 | 0.2045 | 0.2073 | 2,319 | 2,400 |
| Threshold rule | rule | – | – | 1.0000 | 0.4107 | 0.5822 | 0 | 1,778 |
| Logistic Regression | A | 0.5012 | 0.6860 | 0.2962 | 0.6062 | 0.3980 | 4,345 | 1,188 |
| Logistic Regression | B | 0.6013 | 0.7022 | 1.0000 | 0.4107 | 0.5822 | 0 | 1,778 |
| Logistic Regression | C | 0.6013 | 0.7022 | 1.0000 | 0.4107 | 0.5822 | 0 | 1,778 |
| Random Forest | A | 0.6074 | 0.7199 | 0.9992 | 0.4110 | 0.5824 | 1 | 1,777 |
| Random Forest | B | 0.6047 | 0.7082 | 0.7585 | 0.4382 | 0.5555 | 421 | 1,695 |
| Random Forest | C | 0.6047 | 0.7073 | 0.7536 | 0.4379 | 0.5539 | 432 | 1,696 |
| HistGradientBoosting | A | 0.6157 | 0.7236 | 0.8947 | 0.4170 | 0.5688 | 148 | 1,759 |
| HistGradientBoosting | B | 0.6183 | 0.7227 | 0.9281 | 0.4150 | 0.5735 | 97 | 1,765 |
| HistGradientBoosting | C | 0.6183 | 0.7227 | 0.9281 | 0.4150 | 0.5735 | 97 | 1,765 |

**Train vs validation PR-AUC:**

| Model | A | B | C |
|---|---|---|---|
| Logistic Regression | 0.4888 → 0.5012 | 0.5951 → 0.6013 | 0.5951 → 0.6013 |
| Random Forest | 1.0000 → 0.6074 | 0.9997 → 0.6047 | 0.9997 → 0.6047 |
| HistGradientBoosting | 0.7117 → 0.6157 | 0.6658 → 0.6183 | 0.6658 → 0.6183 |

### What the numbers show (observations only, no selection)

- Every model is well above the no-skill PR-AUC (about 0.20).
- **B vs A:** the engineered features raise Logistic Regression's validation PR-AUC from 0.501 to 0.601. For the tree
  models, the difference between A and B is at most 0.003.
- **C vs B:** identical results for Logistic Regression and HistGradientBoosting. Random Forest has the same PR-AUC
  (0.6047) and differs only slightly at the 0.5 cut-off. `combined_sensor_risk` made almost no difference in these runs.
- **At the 0.5 cut-off,** Logistic Regression on B or C makes exactly the same predictions as the threshold rule
  (identical confusion matrices). Only Random Forest A has a higher validation F1 than the rule at 0.5, and only
  negligibly (0.5824 vs 0.5822: one more true positive and one false positive).
- **Overfitting signal:** untuned Random Forest reaches a training PR-AUC of about 1.0 but about 0.60 on validation.
  HistGradientBoosting has a smaller gap (0.05–0.10), and Logistic Regression has none.

These are initial, untuned observations. They don't select a model, and they don't predict tuned or test performance.

## 8. Limitations of these initial results

1. **Untuned.** All settings are library defaults plus class weights. Random Forest in particular runs at unlimited
   depth and memorises the training data.
2. **Single validation window.** All validation numbers come from one chronological window (18 Feb – 1 Mar 2025). They
   are not averaged over several periods, and there are no confidence intervals.
3. **The 0.5 threshold is arbitrary.** Precision, recall and F1 depend heavily on it, and class weighting shifts
   where probabilities fall. Threshold-based comparisons between models are therefore provisional. PR-AUC is the fairer
   comparison at this stage.
4. **The rule has no PR-AUC.** It is compared only at its single operating point.
5. **Fit times are indicative only.** They were measured on one 20-core development machine, vary between runs (the
   first HistGradientBoosting fit tends to take longer), and include the preprocessing steps.
6. **No test data was used,** so nothing here estimates final performance.
7. **Feature importance, error analysis and tuning are not done yet.** The fitted pipelines returned by
   `run_initial_experiments` are meant to be reused for them.
