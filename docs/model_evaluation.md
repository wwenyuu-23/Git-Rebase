# Model Evaluation — Machine Maintenance Prediction (EGT309)

This document covers every modelling result from the untuned models to the final test evaluation: model choice,
initial comparison, feature importance, tuning, PR curves, confusion matrices, overfitting, error analysis, final
model selection, the decision threshold and the test result. Data preparation is described in
[technical_documentation.md](technical_documentation.md).

All numbers come from `docs/results/*.csv`, `saved_model/model_metadata.json` and the notebooks. Environment:
Python 3.14.2, scikit-learn 1.9.1 (pinned), pandas 3.0.3, numpy 2.4.6, `random_state = 42`
(`docs/results/model_evaluation_environment.json`, `tuning_environment.json`).

The notebooks and `docs/results/` are **historical records**: do not re-run or overwrite them ([§19](#19-reproduction)).

| Stage | Notebook / code | Status |
|---|---|---|
| Initial training | `python -m src.modelling.run_training` | ✅ Done |
| Permutation importance, feature set D | [notebooks/04_model_evaluation.ipynb](../notebooks/04_model_evaluation.ipynb) | ✅ Done |
| Tuning, PR curves, confusion matrices, overfitting, error analysis | [notebooks/05_model_tuning_evaluation.ipynb](../notebooks/05_model_tuning_evaluation.ipynb) | ✅ Done |
| Final model, threshold, test evaluation, saving | [notebooks/06_final_model.ipynb](../notebooks/06_final_model.ipynb) | ✅ Done |

---

## 1. Summary

- **Final model:** tuned `HistGradientBoostingClassifier` on feature set D (temperature, vibration_abs,
  high_temperature, high_vibration), alert if P(maintenance) ≥ **0.7463**.
- **Test result (1–11 Mar 2025):** PR-AUC **0.6158** (no-skill 0.195), precision **1.000**, recall **0.404**, F1
  **0.576**, 0 false alarms. Validation and test differ by less than 0.01 on every metric.
- **At this threshold the alerts are identical to the rule** `temperature > 90 OR vibration_abs > 80`. The model's
  added value is its probability ranking, which only matters at a lower threshold.
- **About 60% of maintenance cases look normal on every sensor** and are missed by every model. This caps any
  sensor-only model on this dataset.

## 2. Evaluation design

### 2.1 Data use

| Split | Rows | Period | Positives | Used for |
|---|---|---|---|---|
| Train | 70,000 | 1 Jan – 18 Feb 2025 | 13,752 (19.65%) | fitting every model; `TimeSeriesSplit` tuning |
| Validation | 15,000 | 18 Feb – 1 Mar 2025 | 3,017 (20.11%) | comparing models, feature sets, tuned vs original; choosing the final model and threshold |
| Test | 15,000 | 1 Mar – 11 Mar 2025 | 2,928 (19.52%) | final checks only |

**How the test split was used:**

1. In feature engineering, the frozen thresholds and the rule `temperature > 90 OR vibration_abs > 80` were checked
   once on test (precision 1.000, recall 0.404; [technical_documentation.md §4.4](technical_documentation.md#44-one-time-test-check-of-the-frozen-thresholds)).
2. The model stages (initial training, importance, tuning) did not use the test split.
3. In Stage 4 the final model was evaluated on test **once**, after its settings and threshold were frozen in commit
   `7b4766a`. The rule and the no-skill baseline were reported on test alongside it as references. No other tuned
   model was run on test.

Test results were never used to change a decision.

### 2.2 Metrics

| Metric | Type | Why |
|---|---|---|
| **PR-AUC** (average precision) | Threshold-independent, from `predict_proba` | Main metric. Suited to the 4 : 1 imbalance; no-skill level equals the positive rate (about 0.20) |
| ROC-AUC | Threshold-independent | For completeness; looks more optimistic than PR-AUC under imbalance |
| Precision, recall, F1 (class 1) | At an operating point | Alert quality, share of cases caught, balance of the two |
| Confusion matrix, alert rate | At the same operating point | False alarms (FP) and missed cases (FN) in readings |

Accuracy is not used: always predicting "no maintenance" already scores about 80%. Until Stage 4 every
probabilistic model was compared at a **provisional cut-off of 0.5**; the threshold rule is reported at its single
operating point, without PR-AUC.

## 3. Baselines and why these three models

| Baseline | Why |
|---|---|
| `DummyClassifier(strategy="prior")` | No-skill reference: PR-AUC equals the positive rate, recall 0 |
| `DummyClassifier(strategy="stratified")` | Random guesses at the training positive rate; non-zero recall |
| Threshold rule `temperature > 90 OR vibration_abs > 80` | Simplest serious alternative (`ThresholdRuleClassifier`); any model must justify its complexity against it |

| Model | Untuned configuration | Why it suits this data |
|---|---|---|
| Logistic Regression | `StandardScaler` → `C=1.0`, `class_weight="balanced"`, `solver="lbfgs"`, `max_iter=2000` | Interpretable linear baseline. It cannot form a step at 90 °C from raw temperature alone, so it shows most clearly whether the engineered flags add value |
| Random Forest | 100 trees, unlimited depth, `max_features="sqrt"`, `class_weight="balanced_subsample"` | Learns thresholds and interactions natively; robust to irrelevant features |
| HistGradientBoosting | `learning_rate=0.1`, `max_iter=100`, `max_leaf_nodes=31`, `min_samples_leaf=20`, `class_weight="balanced"`, `early_stopping=False` | Typically strongest on tabular data; fast on 70,000 rows. Early stopping is off because it would make a random, non-chronological internal split |

Class imbalance is handled with class weights only (no resampling). Every model was trained on feature sets A, B and
C, giving 12 pipelines including the 3 baselines.

## 4. Initial (untuned) comparison

Source: [results/initial_model_comparison.csv](results/initial_model_comparison.csv) ·
[figures/initial_model_comparison.png](figures/initial_model_comparison.png). Validation split, 3,017 positives.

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

| Train → validation PR-AUC | A | B | C |
|---|---|---|---|
| Logistic Regression | 0.4888 → 0.5012 | 0.5951 → 0.6013 | 0.5951 → 0.6013 |
| Random Forest | 1.0000 → 0.6074 | 0.9997 → 0.6047 | 0.9997 → 0.6047 |
| HistGradientBoosting | 0.7117 → 0.6157 | 0.6658 → 0.6183 | 0.6658 → 0.6183 |

- Every model is far above the no-skill PR-AUC (about 0.20).
- **B vs A:** the engineered flags raise Logistic Regression from 0.501 to 0.601; the tree models change by at most
  0.003. **C vs B:** `combined_sensor_risk` makes almost no difference.
- At 0.5, Logistic Regression on B/C makes exactly the rule's predictions; no model clearly beats the rule's F1.
- **Overfitting:** untuned Random Forest fits training almost perfectly (PR-AUC ≈ 1.0) but scores about 0.60 on
  validation.

These results were first produced with scikit-learn 1.8.0 and regenerated with the pinned 1.9.1: Logistic
Regression and the baselines are identical, and the tree models differed by at most 0.0033 PR-AUC (1.9.0 and 1.9.1
are identical).

## 5. Feature importance

### 5.1 Method

Permutation importance: shuffle one column of the **validation** data, re-score the fitted model, record the drop in
PR-AUC. 20 repeats, `random_state = 42` (`config/modelling.yaml` → `importance`; code
[src/modelling/importance.py](../src/modelling/importance.py)).

| Level | What is shuffled | What it measures |
|---|---|---|
| `raw_input` | One of the 8 original input columns, before the full pipeline | Reliance on a sensor including every feature derived from it |
| `model_input` | One column of the matrix the classifier receives | Reliance on each individual feature |

A contribution is **reliably positive** (†) when `mean − 2 × SD > 0` over the 20 shuffles; this is a screening rule,
not a significance test. Results: [results/permutation_importance_summary.csv](results/permutation_importance_summary.csv)
(162 rows) and [results/permutation_importance_repeats.csv](results/permutation_importance_repeats.csv) (3,240 shuffles).

### 5.2 Results

**Raw-input level** (mean drop in validation PR-AUC):

| Input | LR A | LR B | LR C | RF A | RF B | RF C | HGB A | HGB B | HGB C |
|---|---|---|---|---|---|---|---|---|---|
| temperature | 0.274 | 0.329 | 0.329 | 0.348 | 0.341 | 0.341 | 0.372 | 0.374 | 0.374 |
| vibration_abs | 0.050 | 0.147 | 0.146 | 0.156 | 0.164 | 0.163 | 0.095 | 0.094 | 0.094 |
| humidity | 0.000 | 0 | 0 | 0.003 | 0 | 0 | −0.001 | 0 | 0 |
| pressure | 0.000 | 0 | 0 | 0.000 | 0 | 0 | −0.002 | 0 | 0 |
| energy_consumption | 0.000 | 0 | 0 | 0.005 | 0 | 0 | 0.000 | 0 | 0 |
| machine_id | 0.000 | 0.000 | 0.000 | 0.000 | −0.002 | −0.001 | 0.000 | 0.001 | 0.001 |
| vibration (signed), temperature_missing | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Signed `vibration` and `temperature_missing` feed no feature set, so exactly 0 is a sanity check. `machine_id` only
selects which median fills a missing temperature.

**Model-input level, sets B / C:**

| Feature | LR B | LR C | RF B | RF C | HGB B | HGB C |
|---|---|---|---|---|---|---|
| temperature | 0.001 | 0.001 | 0.084† | 0.037† | 0.016† | 0.016† |
| vibration_abs | −0.001 | −0.001 | 0.018† | 0.018† | 0.000 | 0.000 |
| high_temperature | **0.136†** | **0.134†** | 0.011† | 0.013† | **0.370†** | **0.370†** |
| temperature_excess | 0.001 | 0.001 | 0.011† | 0.033† | 0 | 0 |
| high_vibration | **0.028†** | **0.027†** | 0.004† | 0.005† | **0.082†** | **0.082†** |
| vibration_excess | −0.001 | −0.001 | 0.011† | 0.008† | 0 | 0 |
| combined_sensor_risk | 0.000 | – | 0 | – | 0 | – |

**Correlated features** (temperature family shuffled together vs the sum of its columns, set B): Logistic Regression
0.329 vs 0.138 (gap 0.191), Random Forest 0.341 vs 0.106 (gap 0.235), HistGradientBoosting 0.374 vs 0.386 (gap
−0.012). A large positive gap means the columns substitute for each other.

Figures: [importance_logistic_regression.png](figures/importance_logistic_regression.png),
[importance_random_forest.png](figures/importance_random_forest.png),
[importance_hist_gradient_boosting.png](figures/importance_hist_gradient_boosting.png),
[importance_algorithm_comparison.png](figures/importance_algorithm_comparison.png),
[importance_feature_set_comparison.png](figures/importance_feature_set_comparison.png).

### 5.3 Findings

1. **Temperature is the key sensor** for all three algorithms (0.27–0.37 PR-AUC when shuffled). **Vibration
   magnitude is second** (0.05–0.16). **Humidity, pressure and energy consumption are not useful** (at most 0.005).
2. Logistic Regression and HistGradientBoosting rely on the flags `high_temperature` and `high_vibration`; Random
   Forest spreads its reliance over correlated substitutes.
3. `temperature_excess`, `vibration_excess` and `combined_sensor_risk` add no information beyond the flags.
4. Feature engineering helps **Logistic Regression only** (PR-AUC 0.501 → 0.601); the trees already find the
   90 °C / 80 mm/s steps in the raw values.

## 6. Feature set D (group decision)

**Decision:** test **feature set D** = `temperature`, `vibration_abs`, `high_temperature`, `high_vibration`, dropping
the three features that added nothing. A, B and C stay unchanged for comparison. D is defined in
`config/modelling.yaml` → `evaluation.candidate_feature_sets` and trained by `train_candidate_feature_sets()`.

| Untuned, validation | PR-AUC B (7 cols) | PR-AUC D (4 cols) | F1 @0.5 B | F1 @0.5 D |
|---|---|---|---|---|
| Logistic Regression | 0.6013 | 0.6013 | 0.5822 | 0.5822 |
| Random Forest | 0.6047 | 0.6046 | 0.5555 | 0.5542 |
| HistGradientBoosting | 0.6183 | 0.6183 | 0.5735 | 0.5735 |

| Model-input importance on D | temperature | vibration_abs | high_temperature | high_vibration |
|---|---|---|---|---|
| Logistic Regression | 0.001 | −0.001 | **0.225** | **0.236** |
| Random Forest | **0.163** | 0.050 | 0.049 | 0.022 |
| HistGradientBoosting | 0.016 | 0.000 | **0.370** | **0.082** |

**Why D:** the same performance as B with 4 inputs instead of 7; clearer importances (temperature-family
substitution gap falls from 0.191 to 0.031 for Logistic Regression and from 0.235 to 0.129 for Random Forest); and
no sensor information lost (raw-input temperature 0.256 and vibration_abs 0.216 for Logistic Regression on D).

**Caveat:** D was chosen by looking at validation importance, so its validation score is slightly optimistic.

## 7. Hyperparameter tuning

Code: [src/modelling/tuning.py](../src/modelling/tuning.py) · settings: `config/modelling.yaml` → `tuning`.

**Why:** under chronological CV, untuned Random Forest scored 0.9998 PR-AUC on its own training rows but 0.595 on
held-out folds; Gradient Boosting had a moderate gap (0.710 vs 0.603).

**How:**

- `TimeSeriesSplit(n_splits=5, gap=0)` on the **training split only**. Each fold fits on all earlier readings
  (11,670 → 58,334) and scores the next 11,666 (≈ 8 days); scoring blocks have maintenance rates of 19.1–20.2%.
- The whole pipeline is refitted inside every fold, so each fold's imputer learns only from that fold's rows.
- `gap = 0` is justified: after a maintenance reading the same machine's next reading needs maintenance 20.2% of the
  time, vs 19.5% after a normal one, so labels do not carry over.
- Scoring: `average_precision`. Tuning was done on **feature set D**; the tuned settings were then re-fitted on A, B
  and C as a robustness check. Validation was used only afterwards.

| Model | Search | Space | Best settings |
|---|---|---|---|
| Logistic Regression | grid, 4 configs | `C` ∈ {0.01, 0.1, 1, 10} | `C = 10` |
| Random Forest | randomized, 20 of 288 | `n_estimators`, `max_depth`, `min_samples_leaf`, `min_samples_split`, `max_features` | 300 trees, `max_depth = 5`, `min_samples_leaf = 20`, `min_samples_split = 10`, `max_features = 1.0` |
| HistGradientBoosting | randomized, 16 of 54 | `learning_rate`, `max_iter`, `max_leaf_nodes`, `min_samples_leaf` | `learning_rate = 0.05`, 100 rounds, 15 leaves, `min_samples_leaf = 100` |

Every searched configuration: [results/tuning_cv_results.csv](results/tuning_cv_results.csv) ·
[figures/tuning_timeseries_folds.png](figures/tuning_timeseries_folds.png) ·
[figures/tuning_random_forest_search.png](figures/tuning_random_forest_search.png).

## 8. Tuned vs untuned (feature set D)

Source: [results/tuned_vs_original_comparison.csv](results/tuned_vs_original_comparison.csv) ·
[figures/tuned_vs_original.png](figures/tuned_vs_original.png).

| Model | Version | Train PR-AUC | CV PR-AUC (± SD) | **Val PR-AUC** | Val ROC-AUC | Val precision @0.5 | Val recall @0.5 | Val F1 @0.5 | Val FP | Val FN |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | original | 0.5951 | 0.5941 ± 0.0042 | 0.6013 | 0.7022 | 1.000 | 0.411 | 0.582 | 0 | 1,778 |
| Logistic Regression | tuned | 0.5951 | 0.5942 ± 0.0044 | 0.6012 | 0.7020 | 1.000 | 0.411 | 0.582 | 0 | 1,778 |
| Random Forest | original | **0.9996** | 0.5953 ± 0.0052 | 0.6046 | 0.7081 | 0.758 | 0.437 | 0.554 | 421 | 1,699 |
| Random Forest | tuned | 0.6161 | 0.6069 ± 0.0069 | **0.6217** | 0.7268 | 0.998 | 0.412 | 0.583 | 2 | 1,775 |
| HistGradientBoosting | original | 0.6658 | 0.6025 ± 0.0095 | 0.6183 | 0.7227 | 0.928 | 0.415 | 0.574 | 97 | 1,765 |
| HistGradientBoosting | tuned | 0.6303 | 0.6059 ± 0.0080 | **0.6232** | 0.7290 | 1.000 | 0.411 | 0.582 | 0 | 1,778 |
| Threshold rule | – | – | – | – | – | 1.000 | 0.411 | 0.582 | 0 | 1,778 |

- **Random Forest** gained most: validation PR-AUC +0.017, and the train–validation gap fell from +0.395 to −0.006.
  Tree depth was decisive.
- **HistGradientBoosting** improved slightly (+0.005) and its gap fell from 0.048 to 0.007.
- **Logistic Regression** did not change (`C` moves CV PR-AUC by ≤ 0.001) and never overfitted.
- All fit times are under 3 s.

**Tuned settings on every feature set** ([results/tuned_feature_set_comparison.csv](results/tuned_feature_set_comparison.csv)):

| Validation PR-AUC | A | B | C | D |
|---|---|---|---|---|
| Logistic Regression | 0.5012 | 0.6013 | 0.6012 | 0.6012 |
| Random Forest | **0.6240** | 0.6217 | 0.6217 | 0.6217 |
| HistGradientBoosting | 0.6200 | **0.6232** | **0.6232** | **0.6232** |

Tuned HistGradientBoosting and tuned Random Forest are practically tied: their differences (≤ 0.003) are smaller than
the CV fold-to-fold spread (about ±0.007). D matches B and C with fewer columns; Logistic Regression needs the flags.

## 9. PR curves

Figures: [pr_curves_original_vs_tuned.png](figures/pr_curves_original_vs_tuned.png),
[pr_curves_feature_sets.png](figures/pr_curves_feature_sets.png).

- **Every model reaches precision 1.0 up to recall ≈ 0.41**, exactly the threshold rule's operating point: all models
  rank the high-temperature and high-vibration readings first.
- **Beyond that point precision collapses.** Tuned HistGradientBoosting: precision 0.73 at recall 0.45, 0.54 at 0.50,
  0.38 at 0.60, 0.24 at 0.80 (no-skill 0.20).
- **Tuning improves this region:** at recall 0.5, Random Forest's precision rises from 0.49 to 0.54 and Gradient
  Boosting's from 0.53 to 0.54. That is where the PR-AUC gains come from.
- At high precision, no model catches more than the rule.

## 10. Confusion matrices (provisional 0.5 cut-off, validation)

Figure: [confusion_matrices_validation.png](figures/confusion_matrices_validation.png).

- **Tuning makes the trees more cautious:** Random Forest false alarms 421 → 2 (missed 1,699 → 1,775); Gradient
  Boosting 97 → 0 (missed 1,765 → 1,778).
- At 0.5, tuned Gradient Boosting and Logistic Regression make exactly the rule's predictions (TP 1,239, FP 0,
  FN 1,778, TN 11,983).
- The untuned Random Forest's extra catches were expensive: 79 more correct alerts for 421 false alarms, about 5
  unnecessary inspections per extra catch.
- Every model misses about 59% of maintenance cases at 0.5.

## 11. Overfitting analysis

Figures: [overfitting_gaps.png](figures/overfitting_gaps.png),
[random_forest_complexity.png](figures/random_forest_complexity.png).

| Train − validation PR-AUC gap | Original | Tuned |
|---|---|---|
| Random Forest | +0.395 | −0.006 |
| HistGradientBoosting | +0.048 | +0.007 |
| Logistic Regression | −0.006 | −0.006 |

| Random Forest `max_depth` (search average) | 5 | 10 | 20 | None |
|---|---|---|---|---|
| Overfitting gap | 0.016 | 0.068 | 0.156 | 0.193 |
| Held-out PR-AUC | 0.606 | 0.606 | 0.602 | 0.602 |

Deeper trees only improve memorisation: the in-fold training score rises from 0.62 (depth 5) to 0.79 (unlimited)
while the held-out score stays at 0.60–0.61. A small gap means training, CV and validation agree; it is not a
guarantee for later periods. Chronological learning curves were not produced.

## 12. False-positive and false-negative analysis

Source: [results/validation_error_analysis.csv](results/validation_error_analysis.csv) ·
[figures/error_analysis_sensor_space.png](figures/error_analysis_sensor_space.png). Validation, 0.5 cut-off.

| Sensor region | Positives | Negatives | Tuned HGB and rule: TP / FP | Tuned RF: TP / FP | Untuned RF: TP / FP | Untuned HGB: TP / FP |
|---|---|---|---|---|---|---|
| Both high | 23 | 0 | 23 / 0 | 23 / 0 | 23 / 0 | 23 / 0 |
| High temperature only | 879 | 0 | 879 / 0 | 879 / 0 | 879 / 0 | 879 / 0 |
| High vibration only | 337 | 0 | 337 / 0 | 337 / 0 | 337 / 0 | 337 / 0 |
| Normal range | 1,778 | 11,983 | 0 / 0 | 3 / 2 | 79 / 421 | 13 / 97 |

- **Every missed case of every model lies in the normal range** (temperature ≤ 90 °C and vibration_abs ≤ 80 mm/s),
  and every reading above either threshold is caught. Tuned Gradient Boosting and the rule make identical errors.
- **Missed cases look healthy:** median temperature 75.0 °C and vibration_abs 50.3 mm/s, against 91.8 °C for caught
  cases.
- **22% of missed cases had an originally missing temperature**, against 14% of all readings and 4% of caught cases.
  An imputed temperature (about 75 °C) can never exceed 90 °C.
- **False alarms of the untuned models were in the normal range:** Random Forest's 421 (median 75 °C) are memorised
  noise; Gradient Boosting's 97 had higher vibration (median 64 mm/s). Tuning removed them; the tuned Random Forest's
  2 false alarms sit at exactly 90.0 °C.
- **Diagnostic only (never model inputs):** among missed cases, 79% have `machine_status = 2`, 63% a non-Normal
  `failure_type`, 19% `predicted_remaining_life < 20` and 8% `anomaly_flag = 1`. Their label comes from conditions
  the five sensors do not show.
- **Errors are spread across machines:** the missed-case rate per machine ranges from 8.6% to 16.0% (SD 0.019).

**Operational meaning:** false negatives leave machines that need maintenance running, and about 59% of cases are
invisible to the sensors at high precision. False positives cost unnecessary inspections; raising recall above 41%
costs roughly one false alarm per correct alert at recall 0.5, and more after that.

## 13. Final model selection

All decisions were made on **validation** with rules fixed in advance, then frozen in `config/modelling.yaml` →
`final_model` and pushed as commit `7b4766a` **before the final model was evaluated on the test split**.
[notebooks/06_final_model.ipynb](../notebooks/06_final_model.ipynb) re-applies the rules and asserts they reproduce
the frozen values.

| Decision | Rule | Outcome |
|---|---|---|
| Model | Highest validation PR-AUC among tuned set-D models; differences < 0.005 (below the CV SD of about 0.007) count as a tie → simpler/faster model | Gradient Boosting 0.6232 vs Random Forest 0.6217 (Δ 0.0014, a tie) → **Gradient Boosting** (100 × 15-leaf trees vs 300 × depth-5 trees) |
| Threshold | Maximise validation F1; cut-off at the midpoint of the score gap | Scores jump from 0.4963 to 0.9963 → **0.7463** |
| Retraining | None | The threshold belongs to the model fitted on the training split |

| Final model | Value |
|---|---|
| Algorithm | `HistGradientBoostingClassifier(learning_rate=0.05, max_iter=100, max_leaf_nodes=15, min_samples_leaf=100, class_weight="balanced", early_stopping=False, random_state=42)` |
| Feature set | D: temperature, vibration_abs, high_temperature, high_vibration |
| Pipeline | impute → engineer → select → model |
| Decision threshold | **0.7463**: alert if P(maintenance) ≥ 0.7463 |
| Training data | Training split only: 70,000 readings, 1 Jan – 18 Feb 2025 |

Logistic Regression was the simplest candidate but scored lower (0.6012). Against the rule, the model offers no gain
at high precision; its justification is the probability ranking (higher PR-AUC) that allows other operating points.

## 14. Threshold trade-off (validation)

Figures: [final_model_validation_scores.png](figures/final_model_validation_scores.png),
[final_model_threshold_tradeoff.png](figures/final_model_threshold_tradeoff.png).

| Rule | Threshold | Precision | Recall | False alarms | Missed |
|---|---|---|---|---|---|
| **Max F1 (frozen)** | **0.7463** | **1.000** | **0.411** | **0** | 1,778 |
| Max recall, precision ≥ 0.90 | 0.4591 | 0.922 | 0.418 | 106 | 1,757 |
| Max recall, precision ≥ 0.75 | 0.4417 | 0.752 | 0.445 | 443 | 1,674 |
| Max recall, precision ≥ 0.50 | 0.4218 | 0.500 | 0.522 | 1,574 | 1,442 |

Going below the frozen threshold costs about **4–5 false alarms per extra maintenance case caught**. F1 weighs a
miss and a false alarm equally; if the maintenance team values them differently, a lower threshold from this table
should be chosen **before** any new evaluation.

## 15. Final test result

Evaluated once, 1–11 Mar 2025, 15,000 readings, 2,928 positives
([results/final_model_test_results.csv](results/final_model_test_results.csv) ·
[figures/final_model_test_evaluation.png](figures/final_model_test_evaluation.png)).

| Metric | Validation | **Test** |
|---|---|---|
| PR-AUC | 0.6232 | **0.6158** (no-skill 0.1952) |
| ROC-AUC | 0.729 | **0.730** |
| Precision | 1.000 | **1.000** |
| Recall | 0.411 | **0.404** |
| F1 | 0.582 | **0.576** |
| TP / FP / FN / TN | 1,239 / 0 / 1,778 / 11,983 | **1,183 / 0 / 1,745 / 12,072** |
| Alert rate | 8.26% | **7.89%** |

- **The model generalises to the later period:** every change is under 0.01, within the CV fold variation.
- **Every test alert was correct**, and 40.4% of maintenance cases were caught.
- **The threshold rule on test gives identical alerts** (TP 1,183, FP 0, FN 1,745), the same result as its
  feature-engineering test check.

## 16. Saved model

| File | Content | In Git |
|---|---|---|
| `outputs/final_model.joblib` | Fitted pipeline including all preprocessing, created by `src/run_pipeline.py` | No (git-ignored) |
| `outputs/run_metadata.json` | Settings, data and **validation** metrics of that run | No (git-ignored) |
| `saved_model/model_metadata.json` | **Historical record**, never overwritten by the pipeline: model, parameters, feature set, threshold, required input columns, scikit-learn version, selection rules, validation and test metrics | Yes |

Usage is shown in [technical_documentation.md §8.1](technical_documentation.md#81-how-the-code-is-reused).

## 17. Limitations

1. **About 60% of maintenance cases are not detected.** Their sensor readings look normal; their labels come from
   derived columns (failure state, remaining-life prediction) the sensors do not reflect.
2. **At the frozen threshold, machine learning adds nothing over the simple rule.** Its value lies in lower
   thresholds.
3. **Imputed temperatures (about 75 °C) can never trigger a temperature alert.** Adding `temperature_missing` as a feature gave only a small
   gain, and re-checking later is unlikely to help (§17.1).
4. **Data-driven thresholds.** 90 °C and 80 mm/s come from this dataset, not from engineering limits, and the sign
   convention of `vibration` is unexplained. The label appears rule-generated near these values, so 100% precision
   should not be expected on real machines.
5. **F1 assumes equal costs** of misses and false alarms.
6. **Validation is slightly optimistic:** it informed several decisions (feature set D, tuned vs original, model,
   threshold). Differences between the tuned tree models are within CV noise.
7. **Limited search and scope:** randomized search covered 20 of 288 (Random Forest) and 16 of 54 (Gradient Boosting)
   combinations, although the top Random Forest configurations were already tied (CV PR-AUC 0.6067–0.6069); tuning
   used set D only; there are no chronological learning curves.
8. **Importance shows model reliance, not causation.** One-at-a-time shuffling understates correlated features and
   creates unrealistic rows; rankings are specific to PR-AUC.
9. **Short test period:** 10 days on the same 50 machines.

### 17.1 Experiments after the final evaluation

The final model, threshold and recorded results are unchanged. The test split was not scored.

| Experiment | Type of result | Finding | Conclusion |
|---|---|---|---|
| [Extra features](feature_experiments.md) | **Measured** on validation | `temperature_missing` raised the final model's PR-AUC by 0.0027, below the 0.005 needed. The best of 16 alternatives reached 0.6300 but with the same recall at 0.7463 | Keep the final model |
| [Re-checking missing temperatures](temperature_recheck_experiment.md) | **Estimated**; cannot be measured with this data | Recall about 0.45 if the original reading is recovered, or about 0.42 with more false alarms if a new reading is taken later (frozen model: 0.411, measured) | Prevent missing readings instead of re-checking |

## 18. Recommendations

- **Use the model as a high-confidence alert, not as the only safeguard.**
- **Agree the cost of a missed failure versus an inspection** with the maintenance team, and pick the threshold from
  §14 accordingly, before any new evaluation.
- **Improve the data rather than the algorithm:** fewer missing temperatures (more reliable or backup sensors), a documented vibration sign
  convention, and access to the signals behind the failure labels.
- **Re-evaluate on later data** and on other machines before relying on the 100% precision.

## 19. Reproduction

```bash
./run.sh                 # or: docker compose run --rm --build pipeline
python -m pytest         # 343 tests; run the pipeline first, see below
```

The pipeline retrains the frozen final model and reports its **validation** metrics (PR-AUC 0.6232). It never scores
the test split, so the test result in §15 is a record and is not reproduced. Run order and details:
[technical_documentation.md §10](technical_documentation.md#10-environment-and-reproduction).

Notebooks 04–06 and `src/modelling/run_training.py` produced the other results here. **Do not re-run them:** by default
they overwrite recorded results; notebook 05 also repeats tuning and notebook 06 the test evaluation.

This document consolidates the earlier [model_training.md](model_training.md), [final_model.md](final_model.md) and
the previous version of this file (Git history), which are kept for reference.
