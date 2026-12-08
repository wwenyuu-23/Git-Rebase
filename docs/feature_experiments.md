# Feature Experiments

**Outcome: the final model is unchanged.** We tested 16 alternatives to the frozen model. One passed our adoption rule, but the
evidence suggests its gain is partly chance, and it catches no more maintenance cases at the frozen threshold.

> **Every score in sections 1–5 is a validation score.** The test data was not scored in these experiments. The recorded test result is in
> [section 6](#6-historical-test-result).

## 1. Method

- **Frozen model:** HistGradientBoosting, feature set D (`temperature`, `vibration_abs`, `high_temperature`, `high_vibration`), alert
  threshold 0.7463.
- **Data:** models were fitted on the 70,000 training readings and scored on the same 15,000 validation readings.
- **Second check:** 5 time-ordered folds within the training data, because validation has already been used for many decisions.
- **Adoption rule, set beforehand:** validation PR-AUC must be at least 0.005 above the frozen model, *and* at least 4 of 5 folds must improve.

| Feature group | What it adds to D |
|---|---|
| missing | `temperature_missing`: 1 if the temperature reading was missing |
| rolling | Mean, maximum and spread of the last 5 readings, and mean of the last 10 |
| lag | The previous two temperature and vibration readings |
| change | Change since the previous reading, and recent trend |
| interaction | Temperature × vibration, and how close either sensor is to its limit |

Rolling, lag and change features use only the current and earlier readings of the same machine.

## 2. Results

"Gain" and "Folds improved" are against the frozen model. Precision, recall and F1 are at 0.7463.

| Model | Features | PR-AUC | Gain | Folds improved | Precision | Recall | F1 | Passes rule |
|---|---|---|---|---|---|---|---|---|
| **HistGradientBoosting** | **D (frozen)** | **0.6232** | – | – | 1.000 | 0.4107 | 0.5822 | – |
| HistGradientBoosting | D + missing | 0.6259 | +0.0027 | 4 of 5 | 1.000 | 0.4107 | 0.5822 | No |
| HistGradientBoosting | D + rolling | 0.6200 | −0.0032 | 2 of 5 | 1.000 | 0.4107 | 0.5822 | No |
| HistGradientBoosting | D + lag | 0.6241 | +0.0009 | 3 of 5 | 1.000 | 0.4107 | 0.5822 | No |
| HistGradientBoosting | D + change | 0.6274 | +0.0042 | 3 of 5 | 1.000 | 0.4107 | 0.5822 | No |
| HistGradientBoosting | D + interaction | 0.6266 | +0.0035 | 3 of 5 | 1.000 | 0.4107 | 0.5822 | No |
| HistGradientBoosting | D + all groups | 0.6256 | +0.0024 | 4 of 5 | 1.000 | 0.4107 | 0.5822 | No |
| HistGradientBoosting | D + missing + rolling | 0.6243 | +0.0011 | 5 of 5 | 1.000 | 0.4107 | 0.5822 | No |
| HistGradientBoosting | D + missing + lag | 0.6300 | +0.0068 | 4 of 5 | 1.000 | 0.4107 | 0.5822 | **Yes** |
| HistGradientBoosting | D + missing + change | 0.6284 | +0.0053 | 3 of 5 | 1.000 | 0.4107 | 0.5822 | No |
| HistGradientBoosting | D + missing + interaction | 0.6261 | +0.0029 | 5 of 5 | 1.000 | 0.4107 | 0.5822 | No |
| Logistic Regression | D | 0.6012 | −0.0220 | 0 of 5 | 1.000 | 0.4107 | 0.5822 | No |
| Logistic Regression | D + missing | 0.6248 | +0.0016 | 5 of 5 | 1.000 | 0.4107 | 0.5822 | No |
| Logistic Regression | D + all groups | 0.6273 | +0.0042 | 4 of 5 | 1.000 | 0.4107 | 0.5822 | No |
| Random Forest | D | 0.6217 | −0.0014 | 3 of 5 | 1.000 | 0.4107 | 0.5822 | No |
| Random Forest | D + missing | 0.6261 | +0.0029 | 4 of 5 | 1.000 | 0.4107 | 0.5822 | No |
| Random Forest | D + all groups | 0.6259 | +0.0027 | 4 of 5 | 1.000 | 0.4110 | 0.5826 | No |

## 3. Why D + missing + lag was not promoted

It had the best validation PR-AUC (0.6300) and passed the rule, but:

1. **The lag features did not help consistently.** Compared with D + missing, they improved only 2 of 5 training folds, and the average fell
   slightly (−0.0005).
2. **Past readings say almost nothing about the current one.** In the training data, a machine's sensor readings have a correlation below 0.005 with its
   earlier ones.
3. **It was the best of 16 alternatives.** With that many attempts, one may pass by luck. The 95% interval for its gain (+0.0009 to +0.0127)
   does not allow for this.
4. **It makes no practical difference at 0.7463:** precision, recall and F1 are unchanged.

## 4. The missing-temperature flag helped every model

Each model is compared with **itself** on feature set D:

| Model | PR-AUC, D | PR-AUC, D + missing | Gain | Folds improved |
|---|---|---|---|---|
| Logistic Regression | 0.6012 | 0.6248 | +0.0236 | 5 of 5 |
| Random Forest | 0.6217 | 0.6261 | +0.0043 | 5 of 5 |
| HistGradientBoosting | 0.6232 | 0.6259 | +0.0027 | 4 of 5 |

**Likely reason:** a missing temperature is filled in with about 75 °C, so an overheating machine can look normal. Among validation readings with
no alert, 19.4% of those with a missing temperature needed maintenance, against 11.8% of the rest. The tree models may already recognise the
filled-in values, which would explain their smaller gains.

It was not adopted because, for the final model, the gain is below 0.005 and its 95% interval includes zero (−0.0012 to +0.0065).

## 5. Thresholds and feature importance

**0.7463 is not too strict.** Every threshold tested from 0.50 to 0.99 gives exactly the same alerts. Going lower costs more than four false alarms for each extra case
caught:

| Threshold | Precision | Recall | False alarms | Extra cases caught | False alarms per extra case |
|---|---|---|---|---|---|
| **0.7463 (frozen)** | **1.000** | **0.4107** | **0** | – | – |
| 0.46 | 0.924 | 0.4176 | 103 | 21 | 4.9 |
| 0.45 | 0.842 | 0.4302 | 244 | 59 | 4.1 |
| 0.44 | 0.709 | 0.4518 | 560 | 124 | 4.5 |
| 0.42 | 0.495 | 0.5250 | 1,614 | 345 | 4.7 |

**The sensor limits and the missing flag matter; history does not.** In the model with every feature group, shuffling `closest_to_limit` (0.156),
`high_vibration` (0.028) or `temperature_missing` (0.022) reduced validation PR-AUC most. No rolling, lag or change feature lost more than 0.001. This
shows what the model relies on, not what causes failures.

**Reproduce:** run `python -m src.run_pipeline`, then `python -m src.run_experiments`. Each run writes to a new folder in `outputs/`.

## 6. Historical test result

Recorded before these experiments, for the frozen model only, and **not comparable with the validation scores above**: PR-AUC 0.6158, precision 1.000, recall
0.4040, F1 0.5755. See [model_evaluation.md](model_evaluation.md#15-final-test-result).
