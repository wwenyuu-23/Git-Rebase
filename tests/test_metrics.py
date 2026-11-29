"""Tests for metric helpers using small hand-checked examples."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.modelling.metrics import evaluate_model, operating_point_metrics, score_metrics


class _ProbModel:
    def __init__(self, scores):
        self.scores = np.asarray(scores)

    def predict_proba(self, X):
        return np.column_stack([1 - self.scores, self.scores])


class _RuleModel:
    def __init__(self, preds):
        self.preds = np.asarray(preds)

    def predict(self, X):
        return self.preds


Y = [1, 1, 0, 0, 1]


def test_operating_point_metrics_by_hand():
    # TP=2 (idx 0,1), FP=1 (idx 2), FN=1 (idx 4), TN=1 (idx 3)
    m = operating_point_metrics(Y, [1, 1, 1, 0, 0])
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 1)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["alert_rate"] == pytest.approx(3 / 5)


def test_no_predicted_positives_gives_zero_not_error():
    m = operating_point_metrics(Y, [0, 0, 0, 0, 0])
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["f1"] == 0.0


def test_score_metrics_perfect_ranking():
    m = score_metrics(Y, [0.9, 0.8, 0.1, 0.2, 0.7])
    assert m["pr_auc"] == pytest.approx(1.0) and m["roc_auc"] == pytest.approx(1.0)


def test_score_metrics_nan_without_scores_or_single_class():
    assert all(math.isnan(v) for v in score_metrics(Y, None).values())
    assert all(math.isnan(v) for v in score_metrics([0, 0], [0.1, 0.2]).values())


def test_probabilistic_model_uses_given_threshold_inclusively():
    model = _ProbModel([0.9, 0.5, 0.4, 0.1, 0.2])
    m = evaluate_model(model, None, Y, threshold=0.5)
    assert m["score_type"] == "probability" and m["threshold"] == 0.5
    assert (m["tp"], m["fp"]) == (2, 0)                    # 0.9 and 0.5 are >= 0.5
    m_low = evaluate_model(model, None, Y, threshold=0.15)
    assert m_low["tp"] == 3


def test_rule_model_is_operating_point_only():
    m = evaluate_model(_RuleModel([1, 0, 0, 0, 1]), None, Y, threshold=0.5)
    assert m["score_type"] == "operating_point"
    assert math.isnan(m["threshold"]) and math.isnan(m["pr_auc"]) and math.isnan(m["roc_auc"])
    assert (m["tp"], m["fn"], m["fp"]) == (2, 1, 0)
    assert m["n_rows"] == 5 and m["positives"] == 3
