# Week 7 Branch Handover

**Status as of 30 Nov 2026.** This document separates **completed** work (✅, exists on a branch and was tested) from
**planned** work (🔲, does not exist yet). Nothing in the "planned" sections has been implemented.

---

## 1. Current progress

### 1.1 Completed: `feature/week7-modeling-foundation` ✅

> ⚠️ This branch exists **only locally** and has **not been pushed** yet. Group members can't see it on GitHub until
> it is reviewed and pushed (see §5).

**Purpose:** a reusable, leakage-safe data preparation layer for all Week 7 models. **No model is trained on this
branch.**

| File | Functionality |
|---|---|
| `config/modelling.yaml` | All settings: data path, column roles, leakage columns, frozen thresholds (temperature 90, vibration_abs 80), feature sets A / B / C, random seed |
| `src/modelling/config.py` | `load_config()` reads and validates the config and rejects target or leakage columns in inputs or feature sets |
| `src/modelling/data.py` | `prepare_datasets()` loads `data/feature_engineered_machine_readings.csv`, restores the 14,000 imputed temperatures to NaN via `temperature_missing`, splits by the existing chronological `data_split` (70,000 / 15,000 / 15,000), and builds X / y without target, timestamp, split or leakage columns |
| `src/modelling/transformers.py` | `GroupMedianImputer` (per-machine temperature medians learned from **training data only**, global-median fallback, drops `machine_id`); `ThresholdFeatureEngineer` (rebuilds the five engineered features with the notebook's exact formulas; learns nothing); `ColumnSelector` |
| `src/modelling/pipeline.py` | `build_preprocessing_pipeline("A" / "B" / "C" or a column list)` chains imputation → feature engineering → column selection |
| `tests/` (4 test files + `conftest.py`), `pytest.ini` | 63 tests |
| `docs/modelling_data_pipeline.md` | Detailed design, usage, assumptions and limitations |
| `requirements.txt` | Adds `pyyaml` and `pytest` |

The cleaning script, both notebooks, the data files and the FE report are **unchanged**.

**Why it matters:** the cleaning script imputed temperature with medians computed over the full dataset, so validation
and test readings leaked into training. The new pipeline re-imputes using training data only. The effect on the data is
small (machine medians shift by at most 0.45 °C), and all five engineered features are identical to the stored CSV.

### 1.2 Verification status

| Item | Status |
|---|---|
| `python -m pytest`: **63 passed, 0 failed, 0 skipped** | ✅ Verified |
| Pipeline features match the stored CSV on all 100,000 rows | ✅ Verified (test) |
| Validation/test data can't change the fitted preprocessing (corruption test plus a control test) | ✅ Verified (test) |
| Feature sets A / B / C identical to `02_feature_engineering.ipynb` | ✅ Verified (test reads the notebook) |
| Environment where tests ran | Windows 11, Python 3.12.3, pandas 3.0.1, scikit-learn 1.8.0, pytest 9.2.0 |
| Tests inside Docker (`python:3.11-slim`, unpinned versions) | ❌ **Not tested** |
| Other OS / Python versions | ❌ **Not tested** |
| Fresh-clone workflow (CSV regenerated from scratch, then tests) | ⚠️ **Partly verified.** The data was regenerated locally on 30 Nov, but not from a fresh clone. Without the CSV, data tests are **skipped**, not failed. |
| `02_feature_engineering.ipynb` run in Jupyter | ⚠️ Run headlessly (all 44 code cells passed), not in an interactive Jupyter session |

### 1.3 Getting started on your machine

```bash
git fetch origin
git switch feature/week7-modeling-foundation   # once it has been pushed
pip install -r requirements.txt
python src/clean_machine_readings.py            # regenerates data/cleaned_machine_readings.csv
# run 02_feature_engineering.ipynb top to bottom -> data/feature_engineered_machine_readings.csv
python -m pytest                                # expect 63 passed, 0 skipped
```

Both data CSVs are git-ignored. If the tests report **skipped**, the CSV is missing or stale.

### 1.4 How later branches should use the foundation

```python
from sklearn.pipeline import Pipeline
from src.modelling.data import prepare_datasets
from src.modelling.pipeline import build_preprocessing_pipeline

data = prepare_datasets()
prep = build_preprocessing_pipeline("B")
model = Pipeline([*prep.steps, ("model", SomeEstimator())])
model.fit(data.X_train, data.y_train)        # preprocessing and model fitted on train only
```

Always load data through `prepare_datasets()`. Never read the stored `temperature` or engineered columns directly,
because they contain the full-data imputation.

---

## 2. Remaining Week 7 features (planned, not yet implemented) 🔲

Each block below is a **separate feature branch**. The design decisions come from the agreed Week 7 implementation plan.

### A. `feature/week7-model-training` 🔲

| Task | Notes / agreed design |
|---|---|
| `DummyClassifier` baseline | `strategy="prior"` and `"stratified"`: no-skill reference (PR-AUC ≈ 0.197) |
| Threshold-rule baseline | Sklearn-compatible `ThresholdRuleClassifier`: `temperature > 90 OR vibration_abs > 80`. The FE report shows precision 1.00 / recall about 0.40 on validation and test, so this is the benchmark to beat. |
| Logistic Regression | `StandardScaler` (with `set_output(transform="pandas")`) → `LogisticRegression(class_weight="balanced")`. **Use `C` / `l1_ratio`, not `penalty`**, which is deprecated in scikit-learn 1.8. |
| Random Forest | `class_weight="balanced_subsample"`; no scaling |
| HistGradientBoosting | `class_weight="balanced"`, **`early_stopping=False`**, because the automatic early stopping makes a random internal split that would break the chronological design |
| Feature sets A, B, C | 3 models × 3 sets, fitted on **train**, scored on **validation** |
| Consistent training configuration | Model parameters and seeds in `config/modelling.yaml`; one `build_model_pipeline(model, feature_set)` function built on the foundation pipeline |
| Tests | Pipelines build, fit and predict; baseline rule is correct; no leakage columns reach any estimator |

### B. `feature/week7-model-evaluation` 🔲

| Task | Notes / agreed design |
|---|---|
| Metrics | One `evaluate()` used for every model: PR-AUC (**primary**), ROC-AUC, precision, recall, F1 for class 1, confusion matrix |
| Confusion matrices and PR curves | All models on one PR plot, with the threshold rule as a single point (its PR-AUC isn't comparable) |
| Hyperparameter tuning | `RandomizedSearchCV` / `GridSearchCV` with **`PredefinedSplit`** (train fold → validation fold), `scoring="average_precision"`, **`refit=False`**, then refit the best parameters **on train only**. Never use shuffled K-fold. Optional robustness check: `TimeSeriesSplit` within train. |
| Overfitting / underfitting | Train vs validation gap; learning curve over chronological slices of train; validation curves (RF `max_depth`, HGB `max_leaf_nodes`) |
| Permutation importance | On **validation**, `scoring="average_precision"`, `n_repeats=10`; raw sensors permuted as the headline result; caveat about correlated engineered features |
| FP / FN analysis | By sensor region, `temperature_missing`, `machine_id`, time. Leakage columns may be used **for diagnosis only**, never as model inputs. |
| Default vs tuned comparison | Before/after table on validation |
| Outputs | `docs/results/*.csv`, `docs/figures/*.png` |

### C. `feature/week7-final-model` 🔲

| Task | Notes / agreed design |
|---|---|
| Final model selection | **Validation results only.** If models are within about 0.01 PR-AUC, prefer the simpler one; compare against the threshold rule. |
| Decision-threshold selection | On validation, with a rule fixed in advance (to be agreed: maximise F1, or highest precision with recall ≥ a target) |
| Freeze | Model, parameters, feature set and threshold recorded before the test set is touched |
| One-time test evaluation | Final model, other tuned models and baselines evaluated on test **once**; results are never used to change anything |
| Save pipeline and metadata | `saved_model/final_model.joblib` (git-ignored) plus `saved_model/model_metadata.json` (committed: parameters, threshold, metrics, versions, data hash) |

---

## 3. Branch dependencies

```
main (c4e231f)
 └─ feature/week7-modeling-foundation   ✅ complete, awaiting review
     └─ feature/week7-model-training    🔲 needs the foundation (data + preprocessing pipeline)
         └─ feature/week7-model-evaluation   🔲 needs trained model pipelines to evaluate and tune
             └─ feature/week7-final-model    🔲 needs completed evaluation and tuning results
```

- **Model training depends on the reviewed modelling foundation.** Every model pipeline is built on
  `build_preprocessing_pipeline()`.
- **Evaluation depends on the foundation and the training implementation.** Tuning, importance and error analysis
  all operate on the model pipelines.
- **Final model selection depends on completed evaluation.** It needs the tuned validation results.

**Recommended integration order** (each step goes through a reviewed PR into `main`):

1. Review, push and merge `feature/week7-modeling-foundation`.
2. Branch `feature/week7-model-training` from the updated `main` → review → merge.
3. Branch `feature/week7-model-evaluation` from the updated `main` → review → merge.
4. Branch `feature/week7-final-model` from the updated `main` → review → merge.

**Possible parallel work:** once the function interfaces are agreed, the metric and plotting helpers for branch B
(`evaluate()`, confusion matrix and PR-curve plots) can be written and unit-tested on synthetic predictions while
branch A is in progress. That branch should then be **rebased onto `main`** after A is merged, before its PR.

---

## 4. Group member responsibilities (proposal, to be agreed)

Ownership is **TBD**. Nothing is assigned yet.

| # | Task | Branch | Can be done independently? | Owner |
|---|---|---|---|---|
| 1 | Review the foundation branch (code, tests, docs) | foundation | ✅ Yes. A good first task for a second member. | TBD |
| 2 | Baselines (`DummyClassifier`, `ThresholdRuleClassifier`) + tests | A | ✅ Yes, given the foundation | TBD |
| 3 | Logistic Regression, Random Forest, HGB pipelines + config | A | ✅ Yes, given the foundation | TBD |
| 4 | Run 3 models × 3 feature sets (default parameters) on validation | A | ⚠️ After 2 and 3 | TBD |
| 5 | Metric and plotting helpers (`evaluate()`, confusion matrices, PR curves) + tests | B | ✅ Yes, can run in parallel with A on synthetic data | TBD |
| 6 | Hyperparameter tuning with `PredefinedSplit` | B | ⚠️ After A is merged | TBD |
| 7 | Overfitting analysis (learning and validation curves) | B | ⚠️ After A | TBD |
| 8 | Permutation importance | B | ⚠️ After A; independent of 6 and 7 | TBD |
| 9 | FP / FN error analysis | B | ⚠️ After 6 (uses tuned models) | TBD |
| 10 | Final selection, threshold, single test run, save model | C | ❌ Needs B complete; best done together | TBD |
| 11 | Modelling notebook (`03_model_development.ipynb`) presenting results | A–C | ⚠️ Grows with each branch | TBD |

**Code-walkthrough note:** every member must be able to explain the code they own. Splitting ownership by module (for
example one person on `baselines.py` / `models.py`, another on `evaluation.py`) keeps contributions identifiable in
Git history for the Version Control and Code Walkthrough marks.

---

## 5. Git workflow (agreed conventions)

1. **One branch per distinct feature** (naming: `feature/week7-<scope>`).
2. **Never develop directly on `main`.** Before branching, run `git fetch origin` and fast-forward `main`
   (`git pull --ff-only`).
3. **Commit frequently.** One logical, reviewable change per commit. Separate `feat` and `test` commits.
4. **Short Conventional Commit messages:** `type: short description`, ideally 3–6 words.
   - Types: `feat`, `fix`, `chore`, `refactor`, `test`, `docs`
   - Examples: `feat: add data loader`, `test: verify data splits`, `docs: explain data pipeline`
5. **Don't push until the branch has been reviewed and approved** by the group. Unpushed branches may have commit
   messages reworded; pushed branches must not be rewritten.
6. **Push feature branches for review** and open a **pull request** into `main` with a short summary and test results.
7. **Never merge without group approval.** At least one other member reviews each PR.
8. **No artificial co-author attribution.** Don't add AI or other `Co-authored-by` trailers, and don't misrepresent
   who wrote a commit. Each member commits their own work under their own identity.
9. **Run `python -m pytest` before every push.** It should show 0 failed and 0 skipped.
10. **Never commit data or model binaries.** The CSVs and `*.joblib` are git-ignored; commit code, config, results
    tables and metadata only.

> **Identity check:** the commits on `feature/week7-modeling-foundation` show an email address as the author *name*,
> because of the local `git config user.name`. Agree whether to set a proper `user.name` for future commits. Each
> member should confirm `git config user.name` / `user.email` before committing.

---

## 6. Completion checklist

### Foundation: `feature/week7-modeling-foundation`
- [x] Data loading, NaN restoration, chronological split, X / y
- [x] Train-fitted `GroupMedianImputer`
- [x] `ThresholdFeatureEngineer` and feature sets A / B / C
- [x] 63 tests passing locally
- [x] Documentation (`docs/modelling_data_pipeline.md`, this handover)
- [ ] Reviewed by a second group member
- [ ] Tests run inside Docker
- [ ] Pushed to GitHub
- [ ] Pull request opened
- [ ] Approved and merged into `main`

### A: `feature/week7-model-training`
- [ ] Branch created from updated `main`
- [ ] `DummyClassifier` baselines
- [ ] Threshold-rule baseline
- [ ] Logistic Regression
- [ ] Random Forest
- [ ] HistGradientBoosting
- [ ] 3 models × feature sets A / B / C on validation
- [ ] Model settings in `config/modelling.yaml`
- [ ] Tests written and passing
- [ ] Reviewed
- [ ] Pushed and PR opened
- [ ] Approved and merged

### B: `feature/week7-model-evaluation`
- [ ] Branch created from updated `main`
- [ ] PR-AUC, ROC-AUC, precision, recall, F1
- [ ] Confusion matrices and PR curves
- [ ] Hyperparameter tuning (`PredefinedSplit`, `refit=False`)
- [ ] Default vs tuned comparison
- [ ] Overfitting / underfitting analysis
- [ ] Permutation feature importance (validation)
- [ ] False-positive / false-negative analysis
- [ ] Results and figures saved under `docs/`
- [ ] Tests written and passing
- [ ] Reviewed
- [ ] Pushed and PR opened
- [ ] Approved and merged

### C: `feature/week7-final-model`
- [ ] Branch created from updated `main`
- [ ] Final model selected on validation results
- [ ] Decision threshold selected on validation (rule agreed in advance)
- [ ] Configuration and threshold frozen
- [ ] One-time test evaluation recorded
- [ ] Final pipeline saved (`saved_model/final_model.joblib`)
- [ ] Metadata saved (`saved_model/model_metadata.json`)
- [ ] Tests written and passing
- [ ] Reviewed
- [ ] Pushed and PR opened
- [ ] Approved and merged

### Week 7 integration
- [ ] All four branches merged into `main` in order
- [ ] `python -m pytest` passes on `main` after each merge
- [ ] Results summarised for the README and presentation
