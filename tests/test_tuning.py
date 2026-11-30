"""Tests for chronological hyperparameter tuning (small slices and grids keep them fast)."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from sklearn.model_selection import TimeSeriesSplit, cross_validate

from src.modelling.config import ConfigError
from src.modelling.models import build_model_pipeline
from src.modelling.tuning import (
    check_chronological, cross_validate_config, make_time_series_cv, search_space, tune_model,
)

SET_D = ["temperature", "vibration_abs", "high_temperature", "high_vibration"]


@pytest.fixture(scope="module")
def small(datasets):
    return datasets.X_train.iloc[:4000], datasets.y_train.iloc[:4000]


@pytest.fixture(scope="module")
def fast_config(config):
    """Same config, but 3 folds and tiny search spaces."""
    cfg = copy.deepcopy(config)
    cfg["tuning"]["cv"]["n_splits"] = 3
    cfg["tuning"]["search"]["random_forest"] = {
        "method": "random", "n_iter": 2,
        "params": {"n_estimators": [20], "max_depth": [3, 5], "min_samples_leaf": [10, 50]},
    }
    cfg["tuning"]["search"]["logistic_regression"]["params"] = {"C": [0.1, 1.0]}
    return cfg


def test_config_uses_time_series_split_on_set_d(config):
    cv = make_time_series_cv(config)
    assert isinstance(cv, TimeSeriesSplit) and cv.n_splits == 5 and cv.gap == 0
    assert config["tuning"]["feature_set"] == "D"


def test_folds_are_chronological_and_stay_inside_the_training_split(datasets, config):
    X = datasets.X_train
    check_chronological(datasets.frames["train"]["timestamp"])
    for fit_idx, score_idx in make_time_series_cv(config).split(X):
        assert fit_idx.max() < score_idx.min()                 # always learn from the past only
        assert score_idx.max() < len(X)                         # never beyond the training split
    last_training_time = datasets.frames["train"]["timestamp"].max()
    assert last_training_time < datasets.frames["validation"]["timestamp"].min()


def test_check_chronological_rejects_unsorted_rows(datasets):
    with pytest.raises(ValueError, match="sorted by time"):
        check_chronological(datasets.frames["train"]["timestamp"].iloc[::-1])


def test_search_space_is_prefixed_and_validated(config):
    space = search_space("random_forest", config)
    assert set(space) == {"model__n_estimators", "model__max_depth", "model__min_samples_leaf",
                          "model__min_samples_split", "model__max_features"}
    assert None in space["model__max_depth"]                  # YAML null -> unlimited depth
    bad = copy.deepcopy(config)
    bad["tuning"]["search"]["random_forest"]["params"]["not_a_param"] = [1]
    with pytest.raises(ConfigError, match="does not accept"):
        search_space("random_forest", bad)


def test_preprocessing_is_refitted_inside_every_fold(small, fast_config):
    """Each fold's imputer learns its own medians, from that fold's training rows only."""
    X, y = small
    out = cross_validate(build_model_pipeline("logistic_regression", SET_D, fast_config), X, y,
                         cv=make_time_series_cv(fast_config), return_estimator=True)
    for (fit_idx, _), fitted in zip(make_time_series_cv(fast_config).split(X), out["estimator"]):
        expected = X.iloc[fit_idx]["temperature"].median()
        assert fitted.named_steps["impute"].global_medians_["temperature"] == pytest.approx(expected)


def test_tune_model_returns_refitted_best_pipeline(small, fast_config):
    X, y = small
    result = tune_model("random_forest", SET_D, "D", X, y, fast_config)
    assert result.best_params["n_estimators"] == 20
    assert result.best_params["max_depth"] in (3, 5)
    fitted = result.best_pipeline.named_steps["model"]
    assert fitted.max_depth == result.best_params["max_depth"]
    assert list(fitted.feature_names_in_) == SET_D
    assert len(result.cv_results) == 2 and result.cv_results["rank_test_score"].iloc[0] == 1
    assert {"mean_test_score", "std_test_score", "mean_train_score", "cv_gap"} <= set(result.cv_results.columns)


def test_grid_search_covers_every_value(small, fast_config):
    X, y = small
    result = tune_model("logistic_regression", SET_D, "D", X, y, fast_config)
    assert sorted(result.cv_results["C"]) == [0.1, 1.0]


def test_cross_validate_config_is_reproducible(small, fast_config):
    X, y = small
    a = cross_validate_config("hist_gradient_boosting", SET_D, X, y, fast_config)
    b = cross_validate_config("hist_gradient_boosting", SET_D, X, y, fast_config)
    assert a == b and len(a["cv_folds"]) == 3 and 0 <= a["cv_mean"] <= 1
    assert np.isclose(a["cv_mean"], np.mean(a["cv_folds"]))
