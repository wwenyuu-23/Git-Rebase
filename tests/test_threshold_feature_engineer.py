"""Tests for ThresholdFeatureEngineer: exact formulas, boundaries and safety checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from src.modelling.transformers import ThresholdFeatureEngineer

ENGINEERED = list(ThresholdFeatureEngineer.ENGINEERED_FEATURES)


@pytest.fixture
def engineer(config):
    return ThresholdFeatureEngineer(
        temperature_threshold=config["thresholds"]["temperature"],
        vibration_threshold=config["thresholds"]["vibration"],
    )


def test_thresholds_in_config_are_the_frozen_notebook_values(config):
    assert config["thresholds"] == {"temperature": 90.0, "vibration": 80.0}


def test_boundary_values_follow_strict_greater_than(engineer):
    X = pd.DataFrame({
        "temperature":   [89.9, 90.0, 90.5, 121.9, 50.0],
        "vibration_abs": [79.9, 80.0, 80.5, 113.8, 10.0],
    })
    out = engineer.fit_transform(X)
    # exactly at the threshold is NOT "high" (the notebook uses ">")
    assert out["high_temperature"].tolist() == [0, 0, 1, 1, 0]
    assert out["high_vibration"].tolist() == [0, 0, 1, 1, 0]
    np.testing.assert_allclose(out["temperature_excess"], [0.0, 0.0, 0.5, 31.9, 0.0])
    np.testing.assert_allclose(out["vibration_excess"], [0.0, 0.0, 0.5, 33.8, 0.0])
    assert out["combined_sensor_risk"].tolist() == [0, 0, 1, 1, 0]


def test_combined_risk_is_logical_and(engineer):
    X = pd.DataFrame({"temperature": [95.0, 95.0, 70.0, 70.0],
                      "vibration_abs": [85.0, 70.0, 85.0, 70.0]})
    out = engineer.fit_transform(X)
    assert out["combined_sensor_risk"].tolist() == [1, 0, 0, 0]


def test_excess_is_positive_exactly_when_flag_is_one(engineer, datasets):
    X = datasets.X_train[["temperature", "vibration_abs"]].dropna()
    out = engineer.fit_transform(X)
    assert ((out["temperature_excess"] > 0) == (out["high_temperature"] == 1)).all()
    assert ((out["vibration_excess"] > 0) == (out["high_vibration"] == 1)).all()


def test_original_columns_are_unchanged_and_features_appended(engineer):
    X = pd.DataFrame({"temperature": [95.0, 70.0], "vibration_abs": [85.0, 70.0], "humidity": [40.0, 41.0]})
    out = engineer.fit_transform(X)
    pd.testing.assert_frame_equal(out[X.columns], X)
    assert list(out.columns) == list(X.columns) + ENGINEERED
    assert list(engineer.get_feature_names_out()) == list(out.columns)


def test_flags_are_integers(engineer):
    out = engineer.fit_transform(pd.DataFrame({"temperature": [95.0], "vibration_abs": [85.0]}))
    for col in ("high_temperature", "high_vibration", "combined_sensor_risk"):
        assert pd.api.types.is_integer_dtype(out[col])


def test_is_stateless(engineer):
    """Fitting on different data must not change the output for the same input."""
    probe = pd.DataFrame({"temperature": [92.0, 70.0], "vibration_abs": [81.0, 60.0]})
    a = clone(engineer).fit(pd.DataFrame({"temperature": [1.0], "vibration_abs": [1.0]})).transform(probe)
    b = clone(engineer).fit(pd.DataFrame({"temperature": [500.0], "vibration_abs": [500.0]})).transform(probe)
    pd.testing.assert_frame_equal(a, b)


def test_rejects_missing_values(engineer):
    X = pd.DataFrame({"temperature": [np.nan], "vibration_abs": [85.0]})
    with pytest.raises(ValueError, match="impute them before"):
        engineer.fit(X).transform(X)


def test_rejects_input_that_already_has_engineered_columns(engineer):
    X = pd.DataFrame({"temperature": [95.0], "vibration_abs": [85.0], "high_temperature": [1]})
    with pytest.raises(ValueError, match="already contains"):
        engineer.fit(X)


def test_rejects_missing_required_column(engineer):
    with pytest.raises(ValueError, match="missing required columns"):
        engineer.fit(pd.DataFrame({"temperature": [95.0]}))
