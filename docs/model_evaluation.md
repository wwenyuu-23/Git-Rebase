# Model Evaluation (Week 7)

Branch: `feature/week7-model-evaluation` · Notebook: `notebooks/04_model_evaluation.ipynb`

| Stage | Content | Status |
|---|---|---|
| 2 | Permutation feature importance (this document) | ✅ Done; feature set D added by group decision |
| 3 | PR curves, confusion matrices, overfitting, error analysis | 🔲 After Stage 2 review |
| 4 | Final comparison, decision threshold, recommendation, one-time test evaluation | 🔲 After Stage 3 review |

The test split is **not used** anywhere in this branch so far.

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
