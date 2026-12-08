"""Building blocks for the threshold and feature experiments (see src/run_experiments.py).

Functions take the training and validation sets explicitly and never receive the test set.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import Pipeline

from .metrics import operating_point_metrics, positive_scores, score_metrics
from .models import build_model_pipeline
from .tuning import check_chronological, make_time_series_cv

PROVISIONAL_THRESHOLD = 0.5            # same cut-off for every model, as in the recorded comparisons


@dataclass
class ExperimentData:
    """Training and validation sets, with the full training rows (for their timestamps and target)."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    train: pd.DataFrame


@dataclass
class Assessment:
    """Scores of one candidate, with its fitted pipeline."""

    summary: dict[str, Any]
    folds: np.ndarray                  # PR-AUC on each chronological training fold
    val_scores: np.ndarray             # P(maintenance) for each validation row
    pipeline: Pipeline


def build_candidate(name: str, columns: Sequence[str], config: dict[str, Any],
                    params: Mapping[str, Any] | None = None, fill_missing: bool = False) -> Pipeline:
    """The project's standard pipeline; ``fill_missing`` adds median imputation for temporal features."""
    pipeline = build_model_pipeline(name, list(columns), config, params)
    if fill_missing:
        position = [step for step, _ in pipeline.steps].index("select") + 1
        pipeline.steps.insert(position, ("fill", SimpleImputer(strategy="median").set_output(transform="pandas")))
    return pipeline


def assess(pipeline: Pipeline, data: ExperimentData, config: dict[str, Any]) -> Assessment:
    """Chronological cross-validation on training rows, then one fit on all of them scored on validation."""
    check_chronological(data.train[config["columns"]["timestamp"]])

    X, y = data.X_train, data.y_train
    folds = []
    for fit_rows, score_rows in make_time_series_cv(config).split(X):
        fitted = clone(pipeline).fit(X.iloc[fit_rows], y.iloc[fit_rows])
        folds.append(average_precision_score(y.iloc[score_rows], positive_scores(fitted, X.iloc[score_rows])))

    start = time.perf_counter()
    fitted = clone(pipeline).fit(X, y)
    seconds = time.perf_counter() - start
    train_pr_auc = average_precision_score(y, positive_scores(fitted, X))
    scores = positive_scores(fitted, data.X_val)
    best, _ = best_f1_threshold(data.y_val, scores)
    val = {**score_metrics(data.y_val, scores), **metrics_at(data.y_val, scores, PROVISIONAL_THRESHOLD)}
    summary = {
        "cv_pr_auc": np.mean(folds), "cv_std": np.std(folds),
        "train_pr_auc": train_pr_auc, "val_pr_auc": val["pr_auc"],
        "train_val_gap": train_pr_auc - val["pr_auc"], "val_roc_auc": val["roc_auc"],
        **{f"{key}_at_0.5": val[key] for key in ("precision", "recall", "f1", "accuracy", "tp", "fp", "fn", "tn")},
        "best_val_f1": metrics_at(data.y_val, scores, best)["f1"],
        "brier": brier_score_loss(data.y_val, scores), "mean_probability": scores.mean(),
        "fit_seconds": seconds,
    }
    return Assessment(summary, np.array(folds), scores, fitted)


# ------------------------------------------------------------
# Thresholds
# ------------------------------------------------------------

def metrics_at(y_true, scores: np.ndarray, threshold: float) -> dict[str, float]:
    """Precision, recall, F1, accuracy and confusion counts for alerts at ``score >= threshold``."""
    metrics = operating_point_metrics(y_true, (np.asarray(scores) >= threshold).astype(int))
    metrics["accuracy"] = (metrics["tp"] + metrics["tn"]) / len(scores)
    return metrics


def threshold_table(y_true, scores: np.ndarray, thresholds: Sequence[float]) -> pd.DataFrame:
    """One row per threshold, with the price of the alerts added by each threshold below the strictest."""
    rows = [{"threshold": value, **metrics_at(y_true, scores, value)} for value in sorted(thresholds)]
    table = pd.DataFrame(rows).rename(columns={"fn": "missed_cases", "fp": "false_alarms"})
    strictest = table.iloc[-1]
    extra_caught = table["tp"] - strictest["tp"]
    extra_alarms = table["false_alarms"] - strictest["false_alarms"]
    table["extra_alarms_per_extra_catch"] = extra_alarms / extra_caught.where(extra_caught > 0)
    return table


def best_f1_threshold(y_true, scores: np.ndarray) -> tuple[float, pd.DataFrame]:
    """Score value with the highest F1, and TP/FP/F1 at every distinct score (highest first)."""
    y, scores = np.asarray(y_true), np.asarray(scores)
    order = np.argsort(-scores, kind="stable")
    last_of_tie = np.append(np.diff(scores[order]) != 0, True)
    tp = np.cumsum(y[order])[last_of_tie]
    alerts = np.flatnonzero(last_of_tie) + 1
    curve = pd.DataFrame({"threshold": scores[order][last_of_tie], "tp": tp, "fp": alerts - tp,
                          "fn": y.sum() - tp, "f1": 2 * tp / (alerts + y.sum())})
    return float(curve.loc[curve["f1"].idxmax(), "threshold"]), curve


def cheapest_thresholds(y_true, scores: np.ndarray, miss_costs: Sequence[float]) -> pd.DataFrame:
    """Threshold with the lowest total cost, if a missed case costs ``k`` times a false alarm."""
    _, curve = best_f1_threshold(y_true, scores)
    rows = []
    for k in miss_costs:
        threshold = curve.loc[(curve["fp"] + k * curve["fn"]).idxmin(), "threshold"]
        rows.append({"miss_cost": k, "threshold": threshold, **metrics_at(y_true, scores, threshold)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------
# Comparisons
# ------------------------------------------------------------

def bootstrap_gain(y_true, baseline: np.ndarray, candidate: np.ndarray, repeats: int, seed: int) -> tuple[float, float]:
    """95% interval for the gain in PR-AUC, resampling the same validation rows for both models."""
    y, rng = np.asarray(y_true), np.random.default_rng(seed)
    gains = []
    for _ in range(repeats):
        rows = rng.integers(0, len(y), len(y))
        gains.append(average_precision_score(y[rows], candidate[rows]) - average_precision_score(y[rows], baseline[rows]))
    return tuple(np.percentile(gains, [2.5, 97.5]))


def compare(baseline: Assessment, candidate: Assessment, y_val, rule: Mapping[str, float],
            repeats: int, seed: int) -> dict[str, Any]:
    """Gain over the baseline and whether it passes the adoption rule."""
    if not len(y_val) == len(baseline.val_scores) == len(candidate.val_scores):
        raise ValueError("Both models must be scored on the same validation rows.")
    if len(baseline.folds) != len(candidate.folds):
        raise ValueError("Both models must be scored on the same training folds.")
    gain = candidate.summary["val_pr_auc"] - baseline.summary["val_pr_auc"]
    improved = int((candidate.folds > baseline.folds).sum())
    low, high = bootstrap_gain(y_val, baseline.val_scores, candidate.val_scores, repeats, seed)
    return {
        "val_gain": gain, "val_gain_low": low, "val_gain_high": high,
        "cv_gain": float((candidate.folds - baseline.folds).mean()), "folds_improved": improved,
        "passes_rule": bool(gain >= rule["min_validation_gain"] and improved >= rule["min_folds_improved"]),
    }


__all__ = [
    "Assessment", "ExperimentData", "assess", "best_f1_threshold", "bootstrap_gain", "build_candidate",
    "cheapest_thresholds", "compare", "metrics_at", "threshold_table",
]
