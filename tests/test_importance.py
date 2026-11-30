"""Tests for permutation feature importance (small slices keep them fast)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from src.modelling.importance import (
    LEVEL_MODEL, LEVEL_RAW, REPEAT_COLUMNS, SUMMARY_COLUMNS,
    model_input_frame, model_input_importance, raw_input_importance,
    run_permutation_importance, split_fitted_pipeline,
)
from src.modelling.models import build_model_pipeline
from src.modelling.training import TrainedModel

MODELS = ["logistic_regression", "random_forest", "hist_gradient_boosting"]
FAST = {"n_repeats": 3, "random_state": 42}


@pytest.fixture(scope="module")
def small(datasets):
    """Chronological slices of train and validation."""
    return (datasets.X_train.iloc[:3000], datasets.y_train.iloc[:3000],
            datasets.X_val.iloc[:1500], datasets.y_val.iloc[:1500])


@pytest.fixture(scope="module")
def fitted(small, config):
    X_tr, y_tr, _, _ = small
    return {(name, fs): build_model_pipeline(name, fs, config).fit(X_tr, y_tr)
            for name in MODELS for fs in ("A", "B")}


def test_split_returns_fitted_preprocessing_and_model_step(fitted):
    pipeline = fitted[("logistic_regression", "B")]
    preprocessing, classifier = split_fitted_pipeline(pipeline)
    assert classifier is pipeline.named_steps["model"]                  # same object, not a refit
    assert [s for s, _ in preprocessing.steps] == ["impute", "engineer", "select", "scale"]


def test_split_rejects_unfitted_or_wrong_pipelines(config):
    with pytest.raises(Exception):
        split_fitted_pipeline(build_model_pipeline("random_forest", "A", config))   # not fitted
    with pytest.raises(ValueError, match="named 'model'"):
        split_fitted_pipeline(Pipeline([("clf", object())]))


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("feature_set", ["A", "B"])
def test_model_input_frame_matches_feature_set_order(fitted, small, config, name, feature_set):
    _, _, X_va, _ = small
    frame = model_input_frame(fitted[(name, feature_set)], X_va)
    assert list(frame.columns) == config["feature_sets"][feature_set]
    assert len(frame) == len(X_va) and not frame.isna().any().any()


def test_model_input_frame_is_scaled_for_logistic_regression_only(fitted, small):
    _, _, X_va, _ = small
    lr = model_input_frame(fitted[("logistic_regression", "B")], X_va)
    rf = model_input_frame(fitted[("random_forest", "B")], X_va)
    expected = fitted[("logistic_regression", "B")].named_steps["scale"].transform(rf)
    np.testing.assert_allclose(lr.to_numpy(), expected.to_numpy())
    assert set(np.unique(rf["high_temperature"])) <= {0, 1}               # unscaled flags


def test_model_input_predictions_match_the_full_pipeline(fitted, small):
    """Scoring the classifier on the transformed frame is the same as scoring the pipeline."""
    _, _, X_va, _ = small
    for pipeline in fitted.values():
        _, classifier = split_fitted_pipeline(pipeline)
        np.testing.assert_allclose(classifier.predict_proba(model_input_frame(pipeline, X_va)),
                                   pipeline.predict_proba(X_va))


def test_raw_input_importance_is_zero_for_unused_columns(fitted, small):
    """Signed vibration and temperature_missing are inputs but feed no feature set."""
    _, _, X_va, y_va = small
    summary = raw_input_importance(fitted[("random_forest", "B")], X_va, y_va, **FAST).summary
    unused = summary.set_index("feature").loc[["vibration", "temperature_missing"]]
    assert (unused["importance_mean"] == 0).all() and (unused["importance_std"] == 0).all()
    assert list(summary["feature"]) == list(X_va.columns)


def test_importance_is_reproducible_and_does_not_change_inputs(fitted, small):
    _, _, X_va, y_va = small
    before = X_va.copy()
    a = model_input_importance(fitted[("hist_gradient_boosting", "B")], X_va, y_va, **FAST)
    b = model_input_importance(fitted[("hist_gradient_boosting", "B")], X_va, y_va, **FAST)
    pd.testing.assert_frame_equal(a.summary, b.summary)
    pd.testing.assert_frame_equal(X_va, before)
    scores = fitted[("hist_gradient_boosting", "B")].predict_proba(X_va)[:, 1]
    assert a.baseline_score == pytest.approx(average_precision_score(y_va, scores))


def test_run_permutation_importance_tables(fitted, small, config):
    _, _, X_va, y_va = small
    trained = {key: TrainedModel(*key, pipeline, 0.0) for key, pipeline in fitted.items()}
    settings = {**config, "importance": {**config["importance"], "n_repeats": 3}}
    summary, repeats = run_permutation_importance(trained, X_va, y_va, settings,
                                                  keys=[("logistic_regression", "B")])
    assert list(summary.columns) == SUMMARY_COLUMNS and list(repeats.columns) == REPEAT_COLUMNS
    assert set(summary["level"]) == {LEVEL_RAW, LEVEL_MODEL}
    model_rows = summary[summary["level"] == LEVEL_MODEL]
    assert list(model_rows["feature"]) == config["feature_sets"]["B"]
    assert len(repeats) == 3 * (len(X_va.columns) + len(config["feature_sets"]["B"]))
    assert summary["reliably_positive"].dtype == bool
