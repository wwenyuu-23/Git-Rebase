# Temperature Re-check Experiment

**Outcome: the model and threshold are unchanged, and a routine re-check is not recommended.** Recovering missing temperatures could raise recall from
0.411 to about 0.45, but only if the **original** reading is recovered. Taking a new reading later is unlikely to help, because overheating in this
data does not last from one reading to the next.

## 1. Question

A missing temperature is filled in with about 75 °C, so an overheating machine can look normal. In validation, 2,055 readings had no temperature and
raised no alert. How many extra maintenance cases could be caught by re-checking them?

## 2. Method

No model was trained or tuned, and the test data was not scored. We used the frozen model's saved validation predictions.

1. **Estimate the share of missing temperatures above 90 °C**, from training data, in two ways:
   - **Known readings:** the share above 90 °C among readings that have a temperature.
   - **Maintenance excess:** how much more often readings without a temperature needed maintenance than readings with a normal one.
2. **Apply each share to the 2,055 validation readings.**
3. **Calculate 95% intervals** with 200,000 simulations, covering both uncertainty in the estimated share and chance in the number of cases found.

Only readings with normal vibration are used in step 1, because high vibration already raises an alert.

**Success rule, set beforehand:** the low end of the recall interval must beat threshold 0.45 (recall 0.430), with no added false alarms.

## 3. Results

| Policy | Type of result | Recall (95% interval) | Extra cases caught | False alarms | Re-checks |
|---|---|---|---|---|---|
| **Frozen model (0.7463)** | Measured | 0.411 | – | 0 | 0 |
| Threshold 0.45 | Measured | 0.430 | 59 | 244 | 0 |
| Re-check, original reading recovered: known readings | **Estimated** | 0.457 (0.449–0.464) | 139 (117–162) | About 0, if the assumptions hold | 2,055 |
| Re-check, original reading recovered: maintenance excess | **Estimated** | 0.451 (0.442–0.461) | 122 (95–151) | About 0, if the assumptions hold | 2,055 |
| Re-check, new reading taken later | **Estimated** | 0.420 (0.416–0.423) | 27 (17–38) | 112 (92–133) | 2,055 |

The success rule is met **only if the original reading is recovered**. In the last row, "false alarms" are alerts where the original reading did not need
maintenance; the machine may be genuinely overheating by then.

**Cost:** about 15–17 re-checks per extra case if the original reading is recovered, or about 76 if a new reading is taken later. A future period of 15,000
readings would need about 2,054 re-checks (95% interval 1,963–2,145).

## 4. Assumptions

| Assumption | Evidence | Verdict |
|---|---|---|
| Temperatures go missing at random | In training data, the missing share does not differ clearly by machine, hour, week, vibration or previous temperature (p ≥ 0.31). It differs slightly by maintenance need (p = 0.08) | Reasonable, but cannot be proved |
| Every temperature above 90 °C needs maintenance | True for all 4,065 such training readings, so the exception rate is likely below 0.07% | Strong in this data; not guaranteed on real machines |
| A re-check gives the original temperature | After a reading above 90 °C, the next one within 2 minutes is above 90 °C 7.1% of the time, against 6.5% for any reading | **Not supported** for a later reading |

**"About 0 false alarms" needs all three to hold.** The intervals do not cover the risk that an assumption is wrong. If temperatures are not missing at
random, the policy would still match threshold 0.45's recall as long as at least 2.9% of the missing readings were above 90 °C (our estimates are 5.9–6.8%).

## 5. Recommendation

- **Keep the frozen model and threshold.**
- **Do not add a routine re-check:** most of its benefit depends on recovering a reading that has already passed.
- **Prevent missing temperatures instead,** for example with a backup sensor or by fixing the fault that loses readings. That would give the model the
  original value.
- **Treat about 0.45 as an estimate, not a result.** The true missing temperatures are unknown, so it cannot be measured with this dataset.

## 6. Reproduce

```bash
python -m src.run_pipeline
python -m src.recheck_experiment
```

Each run writes to a new folder in `outputs/`.

Everything above is based on validation data. The recorded **test** result of the frozen model is separate: see
[model_evaluation.md](model_evaluation.md#15-final-test-result).
