"""Tests for the baseline classifiers (threshold rule and dummies)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.modelling.baselines import ThresholdRuleClassifier
from src.modelling.models import build_model_pipeline, is_probabilistic


@pytest.fixture
def rule(config):
    return ThresholdRuleClassifier(config["thresholds"]["temperature"], config["thresholds"]["vibration"])


def test_rule_is_or_with_strict_thresholds(rule):
    X = pd.DataFrame({"temperature":   [90.0, 90.1, 50.0, 50.0, 95.0],
                      "vibration_abs": [80.0, 10.0, 80.1, 10.0, 95.0]})
    assert rule.fit(X).predict(X).tolist() == [0, 1, 1, 0, 1]


def test_rule_has_no_probability_output(rule, config):
    assert not hasattr(rule, "predict_proba")
    assert not is_probabilistic(build_model_pipeline("threshold_rule", config=config))


def test_rule_ignores_training_labels(rule):
    X = pd.DataFrame({"temperature": [95.0, 50.0], "vibration_abs": [10.0, 10.0]})
    a = rule.fit(X, [0, 0]).predict(X)
    b = rule.fit(X, [1, 1]).predict(X)
    assert a.tolist() == b.tolist() == [1, 0]


def test_rule_rejects_missing_values(rule):
    X = pd.DataFrame({"temperature": [np.nan], "vibration_abs": [10.0]})
    with pytest.raises(ValueError, match="impute"):
        rule.fit(X.fillna(0)).predict(X)


def test_rule_pipeline_reads_only_the_two_sensors(datasets, config):
    pipeline = build_model_pipeline("threshold_rule", config=config).fit(datasets.X_train, datasets.y_train)
    assert list(pipeline["model"].feature_names_in_) == ["temperature", "vibration_abs"]
    # the raw pipeline input is the leakage-free model_inputs
    assert list(pipeline["impute"].feature_names_in_) == config["columns"]["model_inputs"]


def test_rule_pipeline_matches_stored_engineered_flags(datasets, fe_frame, config):
    """On train-fitted imputed data, the rule fires exactly where the notebook's
    high_temperature OR high_vibration flags are 1."""
    pipeline = build_model_pipeline("threshold_rule", config=config).fit(datasets.X_train, datasets.y_train)
    for X in (datasets.X_train, datasets.X_val):
        stored = fe_frame.loc[X.index]
        expected = ((stored["high_temperature"] == 1) | (stored["high_vibration"] == 1)).astype(int)
        assert (pipeline.predict(X) == expected.to_numpy()).all()


def test_dummy_prior_predicts_training_positive_rate(datasets, config):
    pipeline = build_model_pipeline("dummy_prior", config=config).fit(datasets.X_train, datasets.y_train)
    proba = pipeline.predict_proba(datasets.X_val)[:, 1]
    assert np.allclose(proba, datasets.y_train.mean())
    assert pipeline.predict(datasets.X_val).sum() == 0          # always "no maintenance"


def test_dummy_stratified_is_reproducible(datasets, config):
    def predict():
        p = build_model_pipeline("dummy_stratified", config=config).fit(datasets.X_train, datasets.y_train)
        return p.predict(datasets.X_val)
    assert (predict() == predict()).all()
