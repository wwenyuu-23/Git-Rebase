# Week 7 Branch Handover

**Status as of 30 Nov 2026.** ✅ = implemented, tested and merged into `main`. 🔲 = planned, **does not exist yet**.

> **No final model has been selected.** No decision threshold has been tuned, no hyperparameters have been tuned, and
> the test split has not been used by any model.

| Branch | Status |
|---|---|
| `feature/week7-modeling-foundation` | ✅ Merged into `main` (PR #8) |
| `feature/week7-model-training` | ✅ Merged into `main` (via PR #10 and PR #11; see note below). All 19 commits are in `main`. |
| `feature/week7-model-evaluation` | 🔲 Not started. Branch it from the latest `main`. |
| `feature/week7-final-model` | 🔲 Not started |

> **How the training work reached `main`.**
> - PR #9 (`main` ← training) was closed without merging.
> - PR #10 merged the training branch into `feature/week7-modeling-foundation` instead of `main`.
> - PR #11 (titled "modeling foundation") then merged that branch, including the training commits, into `main`.
>
> The result is correct: `main` (`5d55aa7`) has the same contents as the training branch tip (`c87dbb8`), and no commit
> is duplicated. Only the PR titles are misleading. None of PRs #8–#11 has a recorded GitHub review.
>
> **Both week 7 feature branches are now fully merged. Start new work from `main`, not from these branches.**

---

## 1. Current progress

### 1.1 Foundation (merged) ✅

Leakage-safe data preparation. Full details are in `docs/modelling_data_pipeline.md`.

- **`prepare_datasets()`:**
  - loads `data/feature_engineered_machine_readings.csv`
  - restores the 14,000 cleaning-step imputed temperatures to NaN
  - splits by the existing chronological `data_split` (train 70,000 / validation 15,000 / test 15,000)
  - builds X / y without target, timestamp, split or leakage columns
- **`GroupMedianImputer`:** learns per-machine temperature medians from **training data only** (global-median
  fallback) and drops `machine_id`.
- **`ThresholdFeatureEngineer`:** rebuilds the five engineered features with the notebook's exact formulas
  (temperature > 90, vibration_abs > 80).
- **`build_preprocessing_pipeline("A" | "B" | "C" | [columns])`:** impute → engineer → select.

### 1.2 Model training (merged) ✅

Full details and limitations are in `docs/model_training.md`.

**Baselines**

| Baseline | Implementation | Reported as |
|---|---|---|
| `dummy_prior` | `DummyClassifier(strategy="prior")` | Probability scores (no-skill reference) |
| `dummy_stratified` | `DummyClassifier(strategy="stratified", random_state=42)` | Probability scores |
| `threshold_rule` | `ThresholdRuleClassifier` (`src/modelling/baselines.py`): `temperature > 90 OR vibration_abs > 80`, after the same training-only imputation; reads only those two columns | **Single operating point.** It has no `predict_proba`, so PR-AUC and ROC-AUC are blank. |

**Models** (untuned; settings in `config/modelling.yaml` → `models`)

| Model | Configuration |
|---|---|
| Logistic Regression | `StandardScaler` → `C=1.0`, `class_weight="balanced"`, `max_iter=2000`, `solver="lbfgs"`, `random_state=42`. Regularisation via `C`; `penalty=` is not used. |
| Random Forest | `n_estimators=100`, `max_depth=None`, `max_features="sqrt"`, `class_weight="balanced_subsample"`, `n_jobs=-1`, `random_state=42`; no scaling |
| HistGradientBoosting | `learning_rate=0.1`, `max_iter=100`, `max_leaf_nodes=31`, `min_samples_leaf=20`, `class_weight="balanced"`, `early_stopping=False`, `random_state=42`; no scaling |

**Feature sets** (unchanged from the notebook; a test checks this): **A** = 5 raw sensors; **B** = temperature,
vibration_abs and the 5 engineered features; **C** = B without `combined_sensor_risk`.

**Training and validation pipeline**

```
X_train ─┐
         ├─► impute (fit on train) ─► engineer ─► select A/B/C ─► [scale, LR only] ─► model.fit(X_train, y_train)
y_train ─┘
fitted pipeline ─► predict on train and validation ─► metrics
```

- 12 pipelines in total: 3 baselines plus 3 models × 3 feature sets.
- Every pipeline is fitted **once, on the training split only**.
- Validation is used **only to score** the fitted pipelines.
- The test split is never passed to the training functions.

**Metrics recorded** (`src/modelling/metrics.py`, `evaluate_model()`):

- **Threshold-independent:** PR-AUC (average precision) and ROC-AUC, from `predict_proba`.
- **At an operating point:** precision, recall, F1 (class 1), TN/FP/FN/TP and alert rate.
- **Training time:** `fit_seconds`.
- **Operating point used:** probability ≥ **0.5**. This is a provisional, untuned cut-off. The threshold rule uses its
  own predictions.

**Results and output locations** (training and validation only)

| Output | Location |
|---|---|
| Full results (24 rows: 12 pipelines × train/validation) | `docs/results/initial_model_comparison.csv` |
| Figure: validation PR-AUC, train vs validation PR-AUC, validation precision vs recall with the rule | `docs/figures/initial_model_comparison.png` |
| Results table, observations and limitations | `docs/model_training.md` §7–8 |

Headline validation numbers (untuned):

| | PR-AUC A / B / C |
|---|---|
| Dummy prior (no-skill) | 0.2011 |
| Logistic Regression | 0.5012 / 0.6013 / 0.6013 |
| Random Forest | 0.6043 / 0.6052 / 0.6050 |
| HistGradientBoosting | 0.6180 / 0.6216 / 0.6216 |

- The threshold rule scores precision 1.000 / recall 0.411 / F1 0.582 on validation.
- At the provisional 0.5 cut-off, no model has a higher validation F1 than the rule.
- Untuned Random Forest reaches a training PR-AUC of about 1.0 vs about 0.60 on validation.

These are **initial observations, not a model selection.**

### 1.3 How to run

```bash
pip install -r requirements.txt
python src/clean_machine_readings.py               # if data/cleaned_machine_readings.csv is missing or stale
# run 02_feature_engineering.ipynb top to bottom -> data/feature_engineered_machine_readings.csv
python -m src.modelling.run_training               # about 40 s; writes the CSV and PNG above
python -m pytest                                   # about 1 min
```

Metrics are identical on rerun (`random_state: 42`); only `fit_seconds` changes. To write outputs elsewhere, copy
`config/modelling.yaml`, change `experiment.outputs`, and run with `--config <file>`.

### 1.4 Reusing the functions for future experiments

```python
from src.modelling.config import load_config
from src.modelling.data import prepare_datasets
from src.modelling.models import build_model_pipeline
from src.modelling.metrics import evaluate_model, positive_scores
from src.modelling.training import run_initial_experiments, train_model

config = load_config()
data = prepare_datasets(config)

# 1. All 12 initial pipelines, already fitted on train, keyed by (model, feature set)
results, trained = run_initial_experiments(data.X_train, data.y_train, data.X_val, data.y_val, config)
hgb_b = trained[("hist_gradient_boosting", "B")].pipeline        # for permutation importance, error analysis

# 2. A single model with overridden hyperparameters (for tuning)
pipe = build_model_pipeline("random_forest", "B", config, params={"max_depth": 8, "min_samples_leaf": 50})
pipe.fit(data.X_train, data.y_train)
evaluate_model(pipe, data.X_val, data.y_val, threshold=0.5)       # any threshold can be passed

# 3. Grid search: the estimator step is always named "model"
param_grid = {"model__max_depth": [4, 8, None]}                   # use with PredefinedSplit, refit=False

# 4. Probabilities for PR curves / threshold tuning (None for the threshold rule)
val_scores = positive_scores(hgb_b, data.X_val)
```

Rules for reuse:

- **Always fit on `data.X_train` only.** Use `data.X_val` for comparison, tuning and threshold choice.
- **Don't touch `data.X_test`** until the final-model branch evaluates the frozen model once.
- **Use the provided builders and wrappers.** Build pipelines with `build_model_pipeline`, and wrap any extra
  experiment around the existing functions rather than re-implementing preprocessing or metrics.
- **Change behaviour through the config.** Model defaults live in `config/modelling.yaml`; pass `params=` for
  experiments instead of editing the code.

### 1.5 Automated test coverage

`python -m pytest` gives **105 passed, 0 failed, 0 skipped** (Windows 11, Python 3.12.3, pandas 3.0.1, scikit-learn
1.8.0). This was re-run on the updated `main` (`5d55aa7`) after the merges, with the same result.

| Test file | Tests | Covers |
|---|---|---|
| `test_data.py` | 13 | Split sizes, chronological order, NaN restoration, X/y exclusions |
| `test_group_median_imputer.py` | 17 | Training-only medians, fallbacks, no state change during transform |
| `test_threshold_feature_engineer.py` | 10 | Exact formulas, boundaries, statelessness |
| `test_preprocessing_pipeline.py` | 23 | Features match the CSV on all rows; feature sets match the notebook; validation/test can't influence the fit |
| `test_baselines.py` | 8 | Rule logic, no `predict_proba`, rule matches the notebook flags, dummy behaviour |
| `test_models.py` | 18 | Required model settings, scaling only for LR, each model sees exactly its feature set, scaler fitted on train only, reproducibility, `clone`/`set_params` |
| `test_metrics.py` | 6 | Hand-checked metric values, zero-division handling, operating-point-only rule |
| `test_training.py` | 8 | 12-pipeline plan, train/validation rows only, preprocessing fitted on train only, reusable fitted pipelines |
| `test_run_training.py` | 2 | The command writes the CSV and figure, and **never touches the test split** (the test split is replaced by an object that fails on any access) |

| Not yet verified | Status |
|---|---|
| Tests or training inside Docker (`python:3.11-slim`, unpinned packages) | ❌ Not tested |
| Other scikit-learn / pandas versions | ❌ Not tested. `requirements.txt` is unpinned. |
| Fresh clone → regenerate data → tests | ⚠️ Not done end to end. Without the CSV, data-dependent tests are **skipped**, not failed. |

---

## 2. Remaining Week 7 work 🔲

### B. `feature/week7-model-evaluation` 🔲 Not started

The model training branch already provides PR-AUC, ROC-AUC, precision, recall, F1 and confusion-matrix **counts** for
every pipeline. Everything below is still to do:

| Task | Agreed design |
|---|---|
| Hyperparameter tuning | `RandomizedSearchCV` / `GridSearchCV` with **`PredefinedSplit`** (train fold → validation fold), `scoring="average_precision"`, **`refit=False`**, then refit the best parameters on train only. Never use shuffled K-fold. Search spaces go in config. |
| Default vs tuned comparison | Before/after table on validation (PR-AUC and the train–validation gap) |
| PR curves and confusion-matrix plots | All models on one PR plot, with the rule as a point; confusion-matrix figures |
| Overfitting / underfitting analysis | Learning curves (chronological slices of train), validation curves (RF `max_depth`, HGB `max_leaf_nodes`). The initial results already show an untuned RF train/validation gap of about 0.40. |
| Permutation feature importance | On **validation**, `scoring="average_precision"`, `n_repeats=10`; raw sensors permuted as the headline result |
| False-positive / false-negative analysis | By sensor region, `temperature_missing`, `machine_id` and time. Leakage columns may be used for diagnosis only, via `data.frames`. |

### C. `feature/week7-final-model` 🔲 Not started

| Task | Agreed design |
|---|---|
| **Decision-threshold tuning** | Choose the operating threshold on **validation** with a rule fixed in advance (still to agree: maximise F1, or highest precision at a target recall). It replaces the provisional 0.5. |
| **Final model selection** | From **validation** results only. If models are within about 0.01 PR-AUC, prefer the simpler one, and the choice must be justified against the threshold rule. |
| Freeze | Model, parameters, feature set and threshold recorded before the test set is used |
| One-time test evaluation | Final model, other tuned models and baselines evaluated on test **once**; never used to change anything |
| Save pipeline and metadata | `saved_model/final_model.joblib` (git-ignored) plus `saved_model/model_metadata.json` (committed) |

---

## 3. Branch dependencies

```
main  (5d55aa7: foundation via PR #8 + model training via PRs #10/#11)
 └─ feature/week7-model-evaluation      🔲 branch from main; needs the model builders, metrics and fitted pipelines
     └─ feature/week7-final-model        🔲 needs tuning and evaluation results
```

**Integration order:**

1. ✅ Foundation → `main` (PR #8).
2. ✅ Model training → `main` (PR #10 into the foundation branch, then PR #11 into `main`).
3. Branch evaluation from the updated `main` → review → PR into **`main`** → merge.
4. Branch final-model from the updated `main` → review → PR into **`main`** → merge.

> **Lesson from PRs #9–#11:** always check that a PR's **base** is `main` before merging. Don't close a correct PR
> in favour of one with a different base.

**Can start in parallel:** permutation importance and FP/FN analysis only need the fitted pipelines from
`run_initial_experiments`, which is now in `main`, so they can start straight away, even before tuning is
finished.

---

## 4. Group member responsibilities (proposal, to be agreed)

Ownership is **TBD**.

| # | Task | Branch | Can be done independently? | Owner |
|---|---|---|---|---|
| 1 | Post-merge review of the model training code (merged without a recorded GitHub review) | – | ✅ Yes | TBD |
| 2 | Hyperparameter tuning (`PredefinedSplit`, search spaces in config) | evaluation | ✅ Yes; training is merged | TBD |
| 3 | PR curves and confusion-matrix plots | evaluation | ✅ Yes; uses `positive_scores` / `evaluate_model` | TBD |
| 4 | Overfitting analysis (learning and validation curves) | evaluation | ✅ Yes | TBD |
| 5 | Permutation feature importance | evaluation | ✅ Yes; uses the fitted pipelines | TBD |
| 6 | FP / FN error analysis | evaluation | ⚠️ Best after tuning (uses tuned models) | TBD |
| 7 | Default vs tuned comparison | evaluation | ⚠️ After 2 | TBD |
| 8 | Agree the threshold-selection rule | final-model | ✅ Group decision; can happen now | TBD |
| 9 | Threshold tuning, final selection, single test run, save model | final-model | ❌ Needs evaluation complete | TBD |
| 10 | Modelling notebook presenting results | all | ⚠️ Grows with each branch | TBD |

Each member should own identifiable modules (for example `tuning.py`, `importance.py`) so their contribution is visible
in Git history and they can walk through their own code.

---

## 5. Git workflow (agreed conventions)

1. **One branch per distinct feature** (`feature/week7-<scope>`).
2. **Never develop directly on `main`.** Before branching, run `git fetch origin` and fast-forward `main`
   (`git pull --ff-only`).
3. **Commit frequently.** One logical change per commit; separate `feat`, `test`, `fix` and `docs` commits.
4. **Short Conventional Commit messages:** `type: short description` (types `feat`, `fix`, `chore`, `refactor`,
   `test`, `docs`).
5. **Don't push until the branch has been reviewed and approved.** Unpushed commit messages may be reworded; pushed
   history must not be rewritten.
6. **Push feature branches for review** and open a pull request into `main` with a summary and test results.
7. **Never merge without group approval.**
8. **No artificial co-author attribution,** and don't misrepresent who wrote a commit.
9. **Run `python -m pytest` before every push.** It should show 0 failed and 0 skipped.
10. **Never commit data or model binaries.** The CSVs and `*.joblib` are git-ignored; results tables, figures and
    metadata are committed.

---

## 6. Completion checklist

### Foundation: `feature/week7-modeling-foundation`
- [x] Implemented and tested (63 tests)
- [x] Pushed
- [x] Pull request (#8)
- [x] Merged into `main`

### A: `feature/week7-model-training`
- [x] Branch created from the foundation
- [x] `DummyClassifier` baselines (prior, stratified)
- [x] Threshold-rule baseline
- [x] Logistic Regression
- [x] Random Forest
- [x] HistGradientBoosting
- [x] 3 models × feature sets A / B / C on train and validation
- [x] Model settings in `config/modelling.yaml`
- [x] Results CSV and figure generated (`docs/results/`, `docs/figures/`)
- [x] Tests written and passing (105 total)
- [x] Documentation (`docs/model_training.md`, this handover)
- [x] Pushed
- [x] Pull request (#9 closed unmerged; #10 merged into the foundation branch)
- [x] Merged into `main` (via PR #11)
- [x] Tests pass on `main` after the merge (105)
- [ ] Post-merge code review by a second member (no GitHub review was recorded)

### B: `feature/week7-model-evaluation`
- [ ] Branch created from updated `main`
- [ ] Hyperparameter tuning (`PredefinedSplit`, `refit=False`)
- [ ] Default vs tuned comparison
- [ ] PR curves and confusion-matrix plots
- [ ] Overfitting / underfitting analysis
- [ ] Permutation feature importance (validation)
- [ ] False-positive / false-negative analysis
- [ ] Tests written and passing
- [ ] Reviewed, pushed, PR opened
- [ ] Approved and merged

### C: `feature/week7-final-model`
- [ ] Branch created from updated `main`
- [ ] Threshold-selection rule agreed in advance
- [ ] Decision threshold tuned on validation
- [ ] Final model selected on validation results
- [ ] Configuration and threshold frozen
- [ ] One-time test evaluation recorded
- [ ] Final pipeline and metadata saved
- [ ] Tests written and passing
- [ ] Reviewed, pushed, PR opened
- [ ] Approved and merged

### Week 7 integration
- [ ] All branches merged into `main` in order
- [ ] `python -m pytest` passes on `main` after each merge
- [ ] Results summarised for the README and presentation
