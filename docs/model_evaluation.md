# Model Evaluation (Week 7)

Branch: `feature/week7-model-evaluation` · Notebook: `notebooks/04_model_evaluation.ipynb`

| Stage | Content | Status |
|---|---|---|
| 2 | Permutation feature importance (this document) | ✅ Done; awaiting group review |
| 3 | PR curves, confusion matrices, overfitting, error analysis | 🔲 After Stage 2 review |
| 4 | Final comparison, decision threshold, recommendation, one-time test evaluation | 🔲 After Stage 3 review |

The test split is **not used** anywhere in this branch so far.

---

## Stage 2 — Permutation feature importance

### 1. How to reproduce

```bash
python -m pytest tests/test_importance.py        # 13 tests, about 15 s
jupyter nbconvert --to notebook --execute notebooks/04_model_evaluation.ipynb   # about 4 min
```

The notebook re-fits the existing 12 pipelines once with `run_initial_experiments()` (training split only), then
measures importance on the validation split.

**Environment:** Python 3.14.2, scikit-learn 1.9.0, pandas 3.0.3, numpy 2.4.6 (recorded in
`docs/results/model_evaluation_environment.json`). Every number below comes from this environment.

The re-fit reproduces the teammate's scikit-learn 1.8 results:
- Logistic Regression: identical.
- Random Forest and HistGradientBoosting: within 0.0033 PR-AUC.

`docs/results/initial_model_comparison.csv` is left unchanged.

| Validation PR-AUC (this environment) | A | B | C |
|---|---|---|---|
| Logistic Regression | 0.5012 | 0.6013 | 0.6013 |
| Random Forest | 0.6074 | 0.6047 | 0.6047 |
| HistGradientBoosting | 0.6157 | 0.6183 | 0.6183 |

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
| `importance_logistic_regression.png` | Logistic Regression, model-input level, sets A/B/C |
| `importance_random_forest.png` | Random Forest, model-input level, sets A/B/C |
| `importance_hist_gradient_boosting.png` | HistGradientBoosting, model-input level, sets A/B/C |
| `importance_algorithm_comparison.png` | The three algorithms on set B, both levels |
| `importance_feature_set_comparison.png` | Sets A/B/C compared at the raw-input level |

Tables, in `docs/results/`:
- `permutation_importance_summary.csv`: 126 rows of mean, SD, min, max, rank and baseline score.
- `permutation_importance_repeats.csv`: 2,520 individual shuffles.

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

### 6. Questions for group review before Stage 3

- Are the two-level method and the "reliably positive" rule acceptable for the report?
- Should `temperature_excess`, `vibration_excess` and `combined_sensor_risk` be dropped from the final candidate
  feature set, given that they add no information? This would leave temperature, vibration_abs, high_temperature and
  high_vibration.
- The group needs to agree whether everyone uses scikit-learn 1.9.0, or pins one version in `requirements.txt`, so
  that final numbers match across machines.
