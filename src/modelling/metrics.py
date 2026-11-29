"""Metric helpers shared by training and (later) the evaluation branch.

Two kinds of metric are kept separate:

* threshold-independent: PR-AUC (average precision) and ROC-AUC, computed from
  the positive-class probability. Only available for probabilistic models.
* operating-point: precision, recall, F1 and the confusion matrix for one set
  of hard predictions. For probabilistic models the predictions come from a
  given probability threshold; for the threshold rule they come from the rule.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

SCORE_TYPE_PROBABILITY = "probability"
SCORE_TYPE_OPERATING_POINT = "operating_point"


def positive_scores(model, X) -> np.ndarray | None:
    """Probability of class 1, or ``None`` if the model has no ``predict_proba``."""
    if not hasattr(model, "predict_proba"):
        return None
    return model.predict_proba(X)[:, 1]


def score_metrics(y_true, scores: np.ndarray | None) -> dict[str, float]:
    """PR-AUC and ROC-AUC from probability scores (NaN if not applicable)."""
    y_true = np.asarray(y_true)
    if scores is None or len(np.unique(y_true)) < 2:
        return {"pr_auc": math.nan, "roc_auc": math.nan}
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
    }


def operating_point_metrics(y_true, y_pred) -> dict[str, float]:
    """Precision, recall, F1 for class 1, confusion matrix counts and alert rate."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "alert_rate": float(y_pred.mean()) if len(y_pred) else math.nan,
    }


def evaluate_model(model, X, y, threshold: float) -> dict[str, Any]:
    """Evaluate a fitted model or pipeline on one dataset.

    Probabilistic models: AUC metrics from the probabilities, and hard
    predictions ``probability >= threshold``. Models without probabilities
    (the threshold rule): only operating-point metrics from ``predict``.
    """
    scores = positive_scores(model, X)
    if scores is not None:
        y_pred = (scores >= threshold).astype(int)
        score_type, used_threshold = SCORE_TYPE_PROBABILITY, float(threshold)
    else:
        y_pred = np.asarray(model.predict(X)).astype(int)
        score_type, used_threshold = SCORE_TYPE_OPERATING_POINT, math.nan

    y = np.asarray(y)
    return {
        "score_type": score_type,
        "threshold": used_threshold,
        "n_rows": int(len(y)),
        "positives": int(y.sum()),
        **score_metrics(y, scores),
        **operating_point_metrics(y, y_pred),
    }
