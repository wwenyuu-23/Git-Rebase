# Model Evaluation (Week 7)

| Stage | Branch · notebook | Status |
|---|---|---|
| 2 | Permutation feature importance · `feature/week7-model-evaluation` · `notebooks/04_model_evaluation.ipynb` | ✅ Done; feature set D added by group decision |
| 3 | Tuning, PR curves, confusion matrices, overfitting, error analysis · `feature/week7-model-tuning` · `notebooks/05_model_tuning_evaluation.ipynb` | ✅ Done (see the Stage 3 section below) |
| 4 | Decision threshold, final model, one-time test evaluation, saving · `feature/week7-final-model` · `notebooks/06_final_model.ipynb` | ✅ Done: see `docs/final_model.md` |

The test split is **not used** anywhere in Stages 2 and 3. It is used once, in Stage 4, after the final model and
threshold were frozen (commit `7b4766a`).

---

## Stage 2 — Permutation feature importance

### 1. How to reproduce

```bash
python -m pytest tests/test_importance.py tests/test_evaluation.py   # 18 tests, about 25 s
jupyter nbconvert --to notebook --execute notebooks/04_model_evaluation.ipynb   # about 5 min
```

The notebook re-fits the existing 12 pipelines once with `run_initial_experiments()` (training split only), trains
feature set D with `train_candidate_feature_sets()` (section 7), then measures importance on the validation split
for 12 experiments (3 models × sets A, B, C, D).

**Environment:** Python 3.14.2, **scikit-learn 1.9.1** (pinned in `requirements.txt` by group decision), pandas 3.0.3,
numpy 2.4.6, recorded in `docs/results/model_evaluation_environment.json`. The notebook stops with an error if
another scikit-learn version is installed.

- `docs/results/initial_model_comparison.csv` and its figure were regenerated with 1.9.1 using the unchanged
  training command, and the notebook's re-fit reproduces them exactly.
- The first run used scikit-learn 1.8.0: Logistic Regression was identical, and the tree models differed by at most
  0.0033 PR-AUC.
- Versions 1.9.0 and 1.9.1 give identical results.

| Validation PR-AUC (this environment) | A | B | C | D |
|---|---|---|---|---|
| Logistic Regression | 0.5012 | 0.6013 | 0.6013 | 0.6013 |
| Random Forest | 0.6074 | 0.6047 | 0.6047 | 0.6046 |
| HistGradientBoosting | 0.6157 | 0.6183 | 0.6183 | 0.6183 |

### 2. Method

Permutation importance means: shuffle one column of the validation data, re-score the fitted model, and record the
drop in score. Settings come from `config/modelling.yaml`, section `importance`:

| Setting | Value |
|---|---|
| Scoring | `average_precision` (PR-AUC) |
| Repeats | 20 |
| `random_state` | 42 |
| Data | validation split (15,000 readings, 18 Feb – 1 Mar 2025) |

Two levels are measured because the engineered features are built **inside** each pipeline:

| Level | What is shuffled | What it measures |
|---|---|---|
| `raw_input` | One of the 8 original input columns, before the full pipeline | Reliance on a sensor **including** every feature derived from it |
| `model_input` | One column of the matrix the classifier receives (`pipeline[:-1].transform(X_val)`, so 5/7/6 columns for A/B/C, scaled for Logistic Regression), scored with `pipeline.named_steps["model"]` | Reliance on each **individual** feature |

Code: `src/modelling/importance.py`, tested by `tests/test_importance.py`. The tests check that:
- the classifier is the pipeline's own fitted object,
- the transformed columns match the classifier's fitted order,
- scoring the transformed matrix reproduces the pipeline's probabilities,
- unused inputs score exactly 0,
- results are reproducible and the inputs are never modified.

A contribution is called **reliably positive** when `mean − 2 × SD > 0` over the 20 shuffles. The SD reflects shuffle
randomness only, so this is a screening rule, not a significance test.

### 3. Results

**Raw-input level** (mean drop in validation PR-AUC):

| Input | LR A | LR B | LR C | RF A | RF B | RF C | HGB A | HGB B | HGB C |
|---|---|---|---|---|---|---|---|---|---|
| temperature | 0.274 | 0.329 | 0.330 | 0.349 | 0.341 | 0.341 | 0.372 | 0.374 | 0.374 |
| vibration_abs | 0.050 | 0.147 | 0.146 | 0.156 | 0.164 | 0.163 | 0.095 | 0.094 | 0.094 |
| humidity | 0.000 | 0 | 0 | 0.003 | 0 | 0 | −0.002 | 0 | 0 |
| pressure | 0.000 | 0 | 0 | 0.000 | 0 | 0 | −0.002 | 0 | 0 |
| energy_consumption | 0.000 | 0 | 0 | 0.005 | 0 | 0 | 0.000 | 0 | 0 |
| machine_id | 0.000 | 0.000 | 0.000 | 0.000 | −0.002 | −0.001 | 0.000 | 0.001 | 0.001 |
| vibration (signed), temperature_missing | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

- Signed `vibration` and `temperature_missing` are inputs but feed no feature set, so they are exactly 0, which is a
  sanity check.
- `machine_id` only selects which median fills a missing temperature.

**Model-input level, feature sets B / C** (mean drop; † = reliably positive):

| Feature | LR B | LR C | RF B | RF C | HGB B | HGB C |
|---|---|---|---|---|---|---|
| temperature | 0.001 | 0.001 | 0.084† | 0.037† | 0.016† | 0.016† |
| vibration_abs | −0.001 | −0.001 | 0.018† | 0.018† | 0.000 | 0.000 |
| high_temperature | **0.136†** | **0.134†** | 0.011† | 0.013† | **0.370†** | **0.370†** |
| temperature_excess | 0.001 | 0.001 | 0.011† | 0.033† | 0 | 0 |
| high_vibration | **0.028†** | **0.027†** | 0.004† | 0.005† | **0.082†** | **0.082†** |
| vibration_excess | −0.001 | −0.001 | 0.011† | 0.008† | 0 | 0 |
| combined_sensor_risk | 0.000 | – | 0 | – | 0 | – |

On feature set A (model-input = raw-input level), the three models rely on `temperature` (0.27–0.37) and
`vibration_abs` (0.05–0.16) and on nothing else.

**Correlated-feature check** (temperature family = `temperature`, `high_temperature`, `temperature_excess`):

| Set B | Shuffled together (raw level) | Sum of individual columns | Gap |
|---|---|---|---|
| Logistic Regression | 0.329 | 0.138 | 0.191 |
| Random Forest | 0.341 | 0.106 | 0.235 |
| HistGradientBoosting | 0.374 | 0.386 | −0.012 |

A large positive gap means the columns substitute for each other: each one looks small when shuffled alone.

Figures, all in `docs/figures/`:

| Figure | What it shows |
|---|---|
| `importance_logistic_regression.png` | Logistic Regression, model-input level, sets A–D |
| `importance_random_forest.png` | Random Forest, model-input level, sets A–D |
| `importance_hist_gradient_boosting.png` | HistGradientBoosting, model-input level, sets A–D |
| `importance_algorithm_comparison.png` | The three algorithms on set B, both levels |
| `importance_feature_set_comparison.png` | Sets A–D compared at the raw-input level |

Tables, in `docs/results/`:
- `permutation_importance_summary.csv`: 162 rows of mean, SD, min, max, rank and baseline score (sets A–D).
- `permutation_importance_repeats.csv`: 3,240 individual shuffles.

### 4. Findings

1. **Temperature is the key sensor for all three algorithms.** It costs 0.27–0.37 PR-AUC when shuffled. **Absolute
   vibration is second** (0.05–0.16). **Humidity, pressure and energy consumption are not useful**: at most 0.005,
   and sometimes slightly negative.
2. **The algorithms agree on the sensors but use different columns.**
   - Logistic Regression and HistGradientBoosting rely on the binary flags `high_temperature` and `high_vibration`.
   - Random Forest spreads its reliance over correlated substitutes: raw temperature and vibration plus every
     engineered column.
3. **Useful engineered features:** `high_temperature` and `high_vibration` are reliably important for every model.
4. **Engineered features with no added information:**
   - `temperature_excess` and `vibration_excess` add nothing beyond the flags. They are 0 for HistGradientBoosting
     and about 0 for Logistic Regression. Random Forest uses them only as substitutes.
   - `combined_sensor_risk` is 0 for every model, and set C matches set B.
5. **Feature engineering helps Logistic Regression only.**
   - With the flags it extracts more from both sensors (temperature 0.274 → 0.329, vibration_abs 0.050 → 0.147) and
     its PR-AUC rises from 0.501 to 0.601.
   - The tree models already find the 90 °C / 80 steps in the raw values, so their sensor reliance and PR-AUC barely
     change (≤ 0.003).

### 5. Limitations

1. **Correlated features.** Shuffling one column at a time under-states features that have substitutes. This is
   clearest for Random Forest: the temperature family is worth 0.341 together but 0.106 as a sum of columns.
   One-at-a-time shuffling also creates unrealistic rows (e.g. `high_temperature = 1` at 70 °C). The raw-input level
   is the better guide to *sensor* importance.
2. **Model reliance, not causation.** The results show what the fitted models depend on to predict this dataset's
   label. The label appears to be generated by a step at 90 °C / 80 (see the feature engineering report); the
   results do not show a physical mechanism.
3. **One validation window.** The ± values reflect shuffle randomness only, not variation across time periods or
   re-trained models.
4. **Untuned models.** Random Forest is unpruned and fits the training data almost perfectly. Importances may change
   after tuning (Stage 3/4).
5. **Metric-specific.** Rankings are for PR-AUC. A recall-at-threshold metric could rank features differently.
6. **Environment-specific.** The tree models' values can shift slightly with other scikit-learn versions.

### 6. Limitation specific to feature set D

D was chosen by looking at **validation** importance, so its validation score is slightly optimistic. The untouched
test split gives the independent check in Stage 4.

---

## 7. Group decision: feature set D

**Decision:** test a reduced **feature set D** = `temperature`, `vibration_abs`, `high_temperature`,
`high_vibration`. It drops `temperature_excess`, `vibration_excess` and `combined_sensor_risk`, which added no
information (section 4). Sets A, B and C are kept unchanged for comparison.

**Implementation:**
- D lives in `config/modelling.yaml` under `evaluation.candidate_feature_sets`, **not** under `feature_sets`. That
  section must stay identical to the feature engineering notebook, and a test enforces this. The initial experiment
  (`run_initial_experiments`, 12 pipelines) is unchanged.
- `src/modelling/evaluation.py` (`train_candidate_feature_sets`) trains D with the same `build_model_pipeline`,
  training-only fit and `evaluate_trained` metrics.
- `tests/test_evaluation.py` (5 tests) checks four things:
  - D's exact columns,
  - rejection of leakage columns and of label clashes,
  - that every model receives exactly D,
  - that the results format and splits match the initial experiment (train and validation only).

**Results (validation):**

| Model | PR-AUC B (7 cols) | PR-AUC D (4 cols) | F1 @0.5 B | F1 @0.5 D |
|---|---|---|---|---|
| Logistic Regression | 0.6013 | 0.6013 | 0.5822 | 0.5822 |
| Random Forest | 0.6047 | 0.6046 | 0.5555 | 0.5542 |
| HistGradientBoosting | 0.6183 | 0.6183 | 0.5735 | 0.5735 |

**Importance on D (model-input level, all reliably positive except the ≈ 0 values):**

| Model | temperature | vibration_abs | high_temperature | high_vibration |
|---|---|---|---|---|
| Logistic Regression | 0.001 | −0.001 | **0.225** | **0.236** |
| Random Forest | **0.163** | 0.050 | 0.049 | 0.022 |
| HistGradientBoosting | 0.016 | 0.000 | **0.370** | **0.082** |

**Why D is preferred as a candidate:**
1. **Same performance as B with 4 inputs instead of 7.** It is simpler to explain, maintain and deploy.
2. **Clearer importances.** With fewer substitute columns, the substitution gap for the temperature family falls:

   | Temperature family | Gap on B | Gap on D |
   |---|---|---|
   | Logistic Regression | 0.191 | 0.031 |
   | Random Forest | 0.235 | 0.129 |

   Individual importances are therefore closer to each sensor's real contribution.
3. **No sensor information lost.** Raw-input importance of temperature and vibration on D is the same as on B for
   the trees. Logistic Regression shares it more evenly (temperature 0.256, vibration_abs 0.216) at the same PR-AUC.

**Effect on later stages:**
- Stage 3 (PR curves, confusion matrices, overfitting, error analysis) covers **12 experiments**: 3 models × A, B,
  C, D.
- Stage 4 compares D with the other sets when recommending the final model. If D ties with B, D is preferred
  because it is simpler.

### Group decision: scikit-learn version
- **Decided:** use the newest release, **scikit-learn 1.9.1**, pinned in `requirements.txt`. Every team member should
  run `pip install -r requirements.txt` before producing results.

---

## Stage 3 — Hyperparameter tuning and evaluation

Notebook: `notebooks/05_model_tuning_evaluation.ipynb` (about 6–10 min). New code: `src/modelling/tuning.py` and
`src/modelling/diagnostics.py`, tested by `tests/test_tuning.py` (8 tests) and `tests/test_diagnostics.py` (4 tests).
Settings are in `config/modelling.yaml` → `tuning`. Environment: Python 3.14.2, scikit-learn 1.9.1, `random_state = 42`.

### 1. Why tuning was necessary
The initial models used library defaults. Under chronological CV, untuned Random Forest scored **0.9998** PR-AUC on
its own training rows but **0.595** on held-out folds: it memorised the training data. Gradient Boosting had a
moderate gap (0.710 vs 0.603). Tuning looks for settings that predict *later* readings well.

### 2. How TimeSeriesSplit was used
- `TimeSeriesSplit(n_splits=5, gap=0)` on the **training split only** (70,000 readings, 1 Jan – 18 Feb, verified in
  time order with no duplicate timestamps).
- Each fold fits on all earlier readings (11,670 → 58,334) and scores the next 11,666 (≈ 8 days). Maintenance
  rates in the scoring blocks are 19.1–20.2%.
- The full pipeline (impute → engineer → select → [scale] → model) is refitted inside every fold. A test checks that
  each fold's imputer learns its medians from that fold's rows only.
- `gap = 0` is justified: labels are not carried over between a machine's consecutive readings. After a maintenance
  reading the next reading needs maintenance 20.2% of the time, vs 19.5% after a normal one.
- Validation (18 Feb – 1 Mar) was used only **after** tuning, to compare tuned and original models. The test split
  was not used.
- Tuning was done on **feature set D**. The tuned settings were then re-fitted on A, B and C as a robustness check.

| Model | Search | Space | Best settings |
|---|---|---|---|
| Logistic Regression | grid, 4 configs | `C` ∈ {0.01, 0.1, 1, 10} | `C = 10` |
| Random Forest | randomized, 20 of 288 | `n_estimators`, `max_depth`, `min_samples_leaf`, `min_samples_split`, `max_features` | 300 trees, `max_depth = 5`, `min_samples_leaf = 20`, `min_samples_split = 10`, `max_features = 1.0` |
| Gradient Boosting | randomized, 16 of 54 | `learning_rate`, `max_iter`, `max_leaf_nodes`, `min_samples_leaf` | `learning_rate = 0.05`, 100 rounds, 15 leaves, `min_samples_leaf = 100` |

With 4 features, `max_features = sqrt` equals 0.5 (2 features), so only `sqrt` and 1.0 were searched. Class
weighting is unchanged, and Gradient Boosting's `early_stopping=False` is kept, because early stopping would carve
out a random, non-chronological split.

### 3–5. Tuned vs original (feature set D)

| Model | Version | Train PR-AUC | CV PR-AUC (± SD) | **Validation PR-AUC** | Val precision @0.5 | Val recall @0.5 | Val F1 @0.5 | Val FP | Val FN |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | original | 0.595 | 0.594 ± 0.004 | 0.6013 | 1.000 | 0.411 | 0.582 | 0 | 1,778 |
| Logistic Regression | tuned | 0.595 | 0.594 ± 0.004 | 0.6012 | 1.000 | 0.411 | 0.582 | 0 | 1,778 |
| Random Forest | original | **0.9996** | 0.595 ± 0.005 | 0.6046 | 0.758 | 0.437 | 0.554 | 421 | 1,699 |
| Random Forest | tuned | 0.616 | 0.607 ± 0.007 | **0.6217** | 0.998 | 0.412 | 0.583 | 2 | 1,775 |
| Gradient Boosting | original | 0.666 | 0.603 ± 0.010 | 0.6183 | 0.928 | 0.415 | 0.574 | 97 | 1,765 |
| Gradient Boosting | tuned | 0.630 | 0.606 ± 0.008 | **0.6232** | 1.000 | 0.411 | 0.582 | 0 | 1,778 |
| Threshold rule | – | – | – | – | 1.000 | 0.411 | 0.582 | 0 | 1,778 |

**Random Forest overfitting.**
- **The fix:** tree depth is the decisive setting. Average gap by depth across the sampled configurations:

  | `max_depth` | 5 | 10 | 20 | None |
  |---|---|---|---|---|
  | Overfitting gap | 0.016 | 0.068 | 0.156 | 0.193 |

  Held-out PR-AUC is 0.606 at depths 5 and 10, and 0.602 at 20 or unlimited. Larger leaves help somewhat; the
  other settings change PR-AUC by ≤ 0.002.
- **The result:** the train–validation gap fell from **+0.395 to −0.006**, while validation PR-AUC *rose* by
  **0.017**.

**Logistic Regression** did not improve: `C` changes CV PR-AUC by ≤ 0.001, and it never overfitted.

**Gradient Boosting** improved slightly (+0.005 validation PR-AUC), and its gap fell from 0.048 to 0.007. A smaller
learning rate and smaller trees reduce memorisation.

All fit times are under 3 s. Every searched configuration is in `docs/results/tuning_cv_results.csv`, and the
comparison table is in `docs/results/tuned_vs_original_comparison.csv`.

### 6. Best tuned configuration on validation

| Validation PR-AUC (tuned settings) | A | B | C | D |
|---|---|---|---|---|
| Logistic Regression | 0.501 | 0.601 | 0.601 | 0.601 |
| Random Forest | **0.624** | 0.622 | 0.622 | 0.622 |
| Gradient Boosting | 0.620 | **0.623** | **0.623** | **0.623** |

- **Strongest models:** tuned Gradient Boosting (0.623 on B/C/D) and tuned Random Forest (0.622–0.624). The
  difference (≤ 0.003) is smaller than the CV fold-to-fold spread (±0.007), so the two are practically tied.
- **Feature set D** matches B and C with 4 columns.
- **Logistic Regression** needs the engineered flags (A: 0.501).

Source: `docs/results/tuned_feature_set_comparison.csv`.

### 7. What the PR curves reveal
(`docs/figures/pr_curves_original_vs_tuned.png`, `pr_curves_feature_sets.png`)
- **Every model reaches precision 1.0 up to recall ≈ 0.41, which is exactly the threshold rule's operating point.**
  Every model ranks the high-temperature and high-vibration readings first.
- **Beyond that point precision collapses.** For tuned Gradient Boosting:

  | Recall | 0.45 | 0.50 | 0.60 | 0.80 |
  |---|---|---|---|---|
  | Precision | 0.73 | 0.54 | 0.38 | 0.24 |

  No-skill precision is 0.20.
- **Tuning improves this region.** At recall 0.5, Random Forest's precision rises from 0.49 to 0.54 and Gradient
  Boosting's from 0.53 to 0.54. That is where the PR-AUC gains come from.
- At high precision, no model catches more than the rule.

### 8. What the confusion matrices reveal (provisional cut-off 0.5, diagnostic only)
(`docs/figures/confusion_matrices_validation.png`)
- **Tuning makes the tree models more cautious.**
  - Random Forest: false alarms 421 → 2, missed cases 1,699 → 1,775.
  - Gradient Boosting: false alarms 97 → 0, missed cases 1,765 → 1,778.
- **At 0.5, tuned Gradient Boosting and Logistic Regression make exactly the rule's predictions.**
- **The original Random Forest's extra catches came at a high price:** 79 more correct alerts for 421 false alarms,
  about 5 unnecessary inspections per extra catch.
- **Every model misses about 59% of maintenance cases at 0.5.** Choosing a different cut-off is a Stage 4 decision.

### 9. Was overfitting reduced?
(`docs/figures/overfitting_gaps.png`, `random_forest_complexity.png`)
- **Yes.**

  | Model | Train − validation gap, original → tuned |
  |---|---|
  | Random Forest | +0.395 → −0.006 |
  | Gradient Boosting | +0.048 → +0.007 |
  | Logistic Regression | −0.006 (unchanged) |

- **In the Random Forest search, deeper trees only help memorisation.** The in-fold training score rises from 0.62
  (depth 5) to 0.79 (unlimited), while the held-out score stays flat at 0.60–0.61.
- A small gap means the training, CV and validation scores agree. It is not a guarantee for the test period.

### 10. What the error analysis reveals
(`docs/results/validation_error_analysis.csv`, `docs/figures/error_analysis_sensor_space.png`)
- **Every missed maintenance case of every model has temperature ≤ 90 and vibration_abs ≤ 80.** Every reading above
  either threshold is caught.
- **Tuned Gradient Boosting and the rule make identical errors.** Neither catches anything the other misses.
- **Missed cases look like healthy readings.** Their median temperature is 75.0 °C and median vibration_abs 50.3,
  while caught cases have a median temperature of 91.8 °C.
- **22% of missed cases had an originally missing temperature**, against 14% of all readings and 4% of caught cases.
  An imputed temperature (about 75 °C) can never exceed 90 °C, so hot readings with a missing temperature cannot be
  detected.
- **False alarms of the untuned models were in the normal range:**
  - Random Forest: 421, median 75 °C. These are memorised noise rather than a sensor pattern.
  - Gradient Boosting: 97, with higher vibration (median 64).
  
  Tuning removed them. The tuned Random Forest's 2 false alarms are at exactly 90.0 °C, the rule's boundary.
- **Diagnostic only, never model inputs:** among missed cases, 79% have `machine_status = 2`, 63% a non-Normal
  `failure_type`, 19% `predicted_remaining_life < 20` and 8% `anomaly_flag = 1`. Their label comes from conditions the
  five sensors do not show.
- **Errors are spread across machines:** the missed-case rate per machine ranges from 8.6% to 16.0% (SD 0.019).

**Operational meaning:**
- **False negatives** leave machines that need maintenance running. With sensors alone, about 59% of maintenance
  cases are invisible at high precision.
- **False positives** cost unnecessary inspections. Raising recall beyond 41% costs roughly one false alarm per
  correct alert at recall 0.5, and more after that.

### 11. Limitations
1. **One validation window, small margins.** Differences between the tuned tree models (≤ 0.003) are within the CV
   noise.
2. **Randomized search:** 20 of 288 (Random Forest) and 16 of 54 (Gradient Boosting) combinations. The top Random
   Forest configurations were already tied (0.6067–0.6069).
3. **Tuned on set D only.** The other sets reuse D's settings.
4. **Validation is now slightly optimistic,** because it has informed several decisions (set D, tuned vs original).
   The test split remains the independent check.
5. **About 59% of maintenance cases have no sensor signal**, which caps any sensor-only model on this data.
6. **Model reliance and errors are described, not their causes.** The vibration unit and sign are unconfirmed.

### Information for Stage 4 (validation-based recommendation, not a final decision)
- **Candidates:**
  - tuned Gradient Boosting or tuned Random Forest on **set D**, which are tied;
  - Logistic Regression, as the simplest and most interpretable option.
- **The main decision is the cut-off.** At precision 1.0 every model equals the rule (recall 0.41). Higher recall
  requires accepting false alarms (see section 7), so the group must decide how many unnecessary inspections per
  extra catch are acceptable.
- **Untested idea:** adding `temperature_missing` as a feature may reduce the misses caused by imputed temperatures.
