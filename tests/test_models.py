"""Tests for the model pipeline builders (no full-size training here)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler

from src.modelling.config import ConfigError
from src.modelling.models import build_estimator, build_model_pipeline

MODELS = ["logistic_regression", "random_forest", "hist_gradient_boosting"]


@pytest.fixture(scope="module")
def small(datasets):
    """A small chronological slice of train/validation to keep tests fast."""
    return (datasets.X_train.iloc[:3000], datasets.y_train.iloc[:3000],
            datasets.X_val.iloc[:1000], datasets.y_val.iloc[:1000])


def test_required_settings(config):
    lr = build_estimator("logistic_regression", config)
    assert lr.class_weight == "balanced" and lr.max_iter == 2000 and lr.random_state == 42
    rf = build_estimator("random_forest", config)
    assert rf.class_weight == "balanced_subsample" and rf.n_jobs == -1 and rf.random_state == 42
    hgb = build_estimator("hist_gradient_boosting", config)
    assert hgb.class_weight == "balanced" and hgb.early_stopping is False and hgb.random_state == 42


def test_logistic_regression_does_not_set_penalty(config):
    """`penalty=` is deprecated in scikit-learn 1.8, so regularisation is set via C only.
    Checked without relying on the installed version's default for `penalty`."""
    assert "penalty" not in config["models"]["logistic_regression"]["params"]
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*penalty.*")
        build_estimator("logistic_regression", config).fit([[0.0], [1.0]], [0, 1])


def test_only_logistic_regression_is_scaled(config):
    lr = build_model_pipeline("logistic_regression", "B", config)
    assert isinstance(lr.named_steps["scale"], StandardScaler)
    for name in ("random_forest", "hist_gradient_boosting"):
        assert "scale" not in build_model_pipeline(name, "B", config).named_steps


def test_pipeline_shape_and_model_step_name(config):
    for name in MODELS:
        steps = [step for step, _ in build_model_pipeline(name, "A", config).steps]
        assert steps[:3] == ["impute", "engineer", "select"] and steps[-1] == "model"


def test_params_override_config_without_mutating_it(config):
    before = dict(config["models"]["random_forest"]["params"])
    rf = build_estimator("random_forest", config, {"max_depth": 5})
    assert rf.max_depth == 5
    assert config["models"]["random_forest"]["params"] == before


def test_pipelines_are_clonable_for_tuning(config):
    pipeline = build_model_pipeline("logistic_regression", "B", config)
    cloned = clone(pipeline).set_params(model__C=0.1)
    assert cloned.named_steps["model"].C == 0.1


def test_invalid_requests_are_rejected(config):
    with pytest.raises(ConfigError, match="Unknown model"):
        build_estimator("svm", config)
    with pytest.raises(ConfigError, match="needs a feature_set"):
        build_model_pipeline("random_forest", None, config)
    with pytest.raises(ConfigError, match="do not pass a feature_set"):
        build_model_pipeline("threshold_rule", "A", config)


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("feature_set", ["A", "B", "C"])
def test_model_sees_exactly_the_feature_set(small, config, name, feature_set):
    X_tr, y_tr, X_va, _ = small
    pipeline = build_model_pipeline(name, feature_set, config).fit(X_tr, y_tr)
    assert list(pipeline["model"].feature_names_in_) == config["feature_sets"][feature_set]
    proba = pipeline.predict_proba(X_va)
    assert proba.shape == (len(X_va), 2) and np.allclose(proba.sum(axis=1), 1)


def test_scaler_is_fitted_on_training_rows_only(small, config):
    X_tr, y_tr, _, _ = small
    pipeline = build_model_pipeline("logistic_regression", "B", config).fit(X_tr, y_tr)
    expected = pipeline[:3].transform(X_tr).mean().to_numpy()
    np.testing.assert_allclose(pipeline.named_steps["scale"].mean_, expected)


def test_training_is_reproducible(small, config):
    X_tr, y_tr, X_va, _ = small
    for name in ("random_forest", "hist_gradient_boosting"):
        a = build_model_pipeline(name, "B", config).fit(X_tr, y_tr).predict_proba(X_va)
        b = build_model_pipeline(name, "B", config).fit(X_tr, y_tr).predict_proba(X_va)
        np.testing.assert_array_equal(a, b)
