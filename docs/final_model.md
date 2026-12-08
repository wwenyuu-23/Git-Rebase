# Final Model (Stage 4)

> **Historical document, kept for reference.** Do not follow its run commands: they can repeat recorded evaluations or
> overwrite recorded results. See the [README](../README.md) for how to run the project, and
> [technical_documentation.md](technical_documentation.md) and [model_evaluation.md](model_evaluation.md) for the current text.
> The statement below that no code touched the test split before commit `7b4766a` is inaccurate: the threshold rule
> had already been checked on test during feature engineering.

Branch: `feature/week7-final-model` · Notebook: `notebooks/06_final_model.ipynb` · Code: `src/modelling/final_model.py`
(tests: `tests/test_final_model.py`) · Environment: Python 3.14.2, scikit-learn 1.9.1 (pinned), `random_state = 42`

## 1. Decision process
All decisions were made on the **validation split** with rules fixed in advance. The result was frozen in
`config/modelling.yaml` → `final_model` and **pushed as commit `7b4766a` before any code touched the test split**.
The notebook re-applies the rules and asserts that they reproduce the frozen values.

| Decision | Rule | Outcome |
|---|---|---|
| Final model | Highest validation PR-AUC among tuned set-D models; differences < 0.005 count as a tie → simpler/faster model | Gradient Boosting 0.6232 vs Random Forest 0.6217 (tie, Δ 0.0014) → **Gradient Boosting** (100 × 15-leaf trees vs 300 × depth-5 trees) |
| Decision threshold | Maximise validation F1; place the cut-off at the midpoint of the score gap | Validation scores jump from **0.4963** to **0.9963** → threshold **0.7463** |
| Retraining | None | The threshold belongs to the model fitted on the training split |

## 2. The final model
| Item | Value |
|---|---|
| Algorithm | `HistGradientBoostingClassifier(learning_rate=0.05, max_iter=100, max_leaf_nodes=15, min_samples_leaf=100, class_weight="balanced", early_stopping=False, random_state=42)` |
| Feature set | **D**: `temperature`, `vibration_abs`, `high_temperature`, `high_vibration` |
| Pipeline | `impute` (per-machine temperature medians from training) → `engineer` (temperature > 90, vibration_abs > 80) → `select` (set D) → `model` |
| Decision threshold | **0.7463**: alert if P(maintenance) ≥ 0.7463 |
| Training data | training split only: 70,000 readings, 1 Jan – 18 Feb 2025 |

## 3. Threshold trade-off (validation)
| Rule | Threshold | Precision | Recall | False alarms | Missed |
|---|---|---|---|---|---|
| **Max F1 (frozen)** | **0.7463** | **1.000** | **0.411** | **0** | 1,778 |
| Max recall, precision ≥ 0.90 | 0.4591 | 0.922 | 0.418 | 106 | 1,757 |
| Max recall, precision ≥ 0.75 | 0.4417 | 0.752 | 0.445 | 443 | 1,674 |
| Max recall, precision ≥ 0.50 | 0.4218 | 0.500 | 0.522 | 1,574 | 1,442 |

Going below the frozen threshold costs about **4–5 false alarms per extra maintenance case caught**.

## 4. One-time test evaluation (1 – 11 Mar 2025, 15,000 readings)
| Metric | Validation | **Test** |
|---|---|---|
| PR-AUC | 0.6232 | **0.6158** (no-skill 0.195) |
| ROC-AUC | 0.729 | **0.730** |
| Precision | 1.000 | **1.000** |
| Recall | 0.411 | **0.404** |
| F1 | 0.582 | **0.576** |
| TP / FP / FN / TN | 1,239 / 0 / 1,778 / 11,983 | **1,183 / 0 / 1,745 / 12,072** |

- **The model generalises to the later period.** All changes are under 0.01, within the cross-validation fold
  variation.
- **Every test alert was correct**, and 40.4% of maintenance cases were caught.
- **At this threshold the alerts are identical to the rule** `temperature > 90 OR vibration_abs > 80`. The model's
  added value is its probability ranking (PR-AUC 0.616), which only matters if a lower threshold is chosen.

Results: `docs/results/final_model_test_results.csv`. Figures:
- `docs/figures/final_model_validation_scores.png`
- `docs/figures/final_model_threshold_tradeoff.png`
- `docs/figures/final_model_test_evaluation.png`

## 5. Saved model and how to use it
| File | Content | In Git |
|---|---|---|
| `saved_model/final_model.joblib` | the fitted pipeline (all preprocessing included) | no, git-ignored. Regenerate by running `notebooks/06_final_model.ipynb` |
| `saved_model/model_metadata.json` | model, settings, feature set, threshold, required input columns, scikit-learn version, selection rules, validation and test metrics | yes |

```python
from src.modelling.final_model import load_final_model, predict_alerts

pipeline, metadata = load_final_model()     # refuses a different scikit-learn version
alerts = predict_alerts(pipeline, new_readings, metadata["decision_threshold"])
# new_readings must contain metadata["required_input_columns"]:
# machine_id, temperature (may be missing), vibration, vibration_abs, humidity, pressure,
# energy_consumption, temperature_missing
# -> columns maintenance_probability and maintenance_alert (0/1)
```

## 6. Limitations
1. **About 60% of maintenance cases are not detected.** Their sensor readings look normal, and their labels come from
   derived columns (failure state, remaining-life prediction) that the sensors do not reflect.
2. **At the frozen threshold, machine learning adds nothing over the simple rule.** Its value lies in alternative
   thresholds.
3. **Imputed temperatures (≈ 75 °C) can never trigger an alert.** Adding `temperature_missing` as a feature is
   untested.
4. **Data-driven thresholds.** 90 °C / 80 come from the data, not from engineering limits, and the vibration unit is
   unconfirmed.
5. **F1 assumes equal costs.** The threshold weighs misses and false alarms equally; the real cost ratio should come
   from the maintenance team.
6. **Short test period.** It covers 10 days and the same 50 machines.

## 7. Recommendations
- **Use the model as a high-confidence alert, not as the only safeguard.**
- **Agree the cost of a missed failure versus an inspection** with the maintenance team. If misses are much more
  costly, pick a lower threshold from section 3, and do so before any new evaluation.
- **Improve the data:** fewer missing temperatures, confirmed vibration units, and access to the signals behind the
  failure labels.
