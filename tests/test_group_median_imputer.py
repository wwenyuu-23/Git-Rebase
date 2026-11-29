"""Tests for GroupMedianImputer: train-only fitting, fallbacks and safety checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from src.modelling.transformers import GroupMedianImputer

NAN = np.nan


@pytest.fixture
def toy_train():
    # machine 1: observed 10, 20, 30 -> median 20
    # machine 2: observed 100, 300   -> median 200
    # machine 3: never observed      -> must fall back to the global median
    return pd.DataFrame({
        "machine_id":  [1, 1, 1, 1, 2, 2, 2, 3],
        "temperature": [10.0, 20.0, 30.0, NAN, 100.0, 300.0, NAN, NAN],
        "humidity":    [1.0] * 8,
    })


def test_learns_group_and_global_medians(toy_train):
    imputer = GroupMedianImputer().fit(toy_train)
    assert imputer.group_medians_.loc[1, "temperature"] == 20.0
    assert imputer.group_medians_.loc[2, "temperature"] == 200.0
    # global median of the observed values 10, 20, 30, 100, 300
    assert imputer.global_medians_["temperature"] == 30.0


def test_fills_with_group_median_and_keeps_observed_values(toy_train):
    out = GroupMedianImputer().fit_transform(toy_train)
    assert out["temperature"].tolist() == [10.0, 20.0, 30.0, 20.0, 100.0, 300.0, 200.0, 30.0]
    assert out["humidity"].tolist() == toy_train["humidity"].tolist()


def test_group_with_no_observed_values_uses_global_median(toy_train):
    out = GroupMedianImputer().fit_transform(toy_train)
    assert out["temperature"].iloc[-1] == 30.0        # machine 3


def test_unseen_machine_uses_global_median(toy_train):
    imputer = GroupMedianImputer().fit(toy_train)
    new = pd.DataFrame({"machine_id": [99], "temperature": [NAN], "humidity": [1.0]})
    assert imputer.transform(new)["temperature"].tolist() == [30.0]


def test_missing_machine_id_uses_global_median(toy_train):
    imputer = GroupMedianImputer().fit(toy_train)
    new = pd.DataFrame({"machine_id": [NAN], "temperature": [NAN], "humidity": [1.0]})
    assert imputer.transform(new)["temperature"].tolist() == [30.0]


def test_machine_id_is_dropped_from_output(toy_train):
    imputer = GroupMedianImputer().fit(toy_train)
    out = imputer.transform(toy_train)
    assert "machine_id" not in out.columns
    assert list(imputer.get_feature_names_out()) == list(out.columns) == ["temperature", "humidity"]


def test_machine_id_can_be_kept_when_requested(toy_train):
    out = GroupMedianImputer(drop_group=False).fit_transform(toy_train)
    assert "machine_id" in out.columns


def test_transform_does_not_mutate_input_or_fitted_state(toy_train):
    imputer = GroupMedianImputer().fit(toy_train)
    before_input = toy_train.copy()
    before_groups = imputer.group_medians_.copy()
    other = toy_train.assign(temperature=[NAN, 999.0, 999.0, 999.0, NAN, 999.0, 999.0, NAN])
    imputer.transform(other)
    pd.testing.assert_frame_equal(toy_train, before_input)
    pd.testing.assert_frame_equal(imputer.group_medians_, before_groups)
    assert imputer.global_medians_["temperature"] == 30.0


def test_is_sklearn_clonable(toy_train):
    imputer = GroupMedianImputer(group_col="machine_id", columns=("temperature",))
    cloned = clone(imputer)
    assert cloned.get_params() == imputer.get_params()
    assert not hasattr(cloned, "group_medians_")


# --- safety checks --------------------------------------------------------------

def test_transform_before_fit_raises(toy_train):
    with pytest.raises(NotFittedError):
        GroupMedianImputer().transform(toy_train)


def test_rejects_non_dataframe():
    with pytest.raises(TypeError):
        GroupMedianImputer().fit(np.zeros((3, 2)))


def test_rejects_missing_columns():
    with pytest.raises(ValueError, match="missing required columns"):
        GroupMedianImputer().fit(pd.DataFrame({"temperature": [1.0]}))


def test_rejects_column_that_is_entirely_missing():
    df = pd.DataFrame({"machine_id": [1, 2], "temperature": [NAN, NAN]})
    with pytest.raises(ValueError, match="every value is missing"):
        GroupMedianImputer().fit(df)


def test_rejects_different_columns_at_transform(toy_train):
    imputer = GroupMedianImputer().fit(toy_train)
    with pytest.raises(ValueError, match="columns differ"):
        imputer.transform(toy_train.drop(columns="humidity"))


# --- 4. Real data: medians come from the training split only ---------------------

def test_real_medians_equal_training_only_medians(datasets):
    imputer = GroupMedianImputer().fit(datasets.X_train)
    expected = datasets.X_train.groupby("machine_id")["temperature"].median()
    pd.testing.assert_series_equal(
        imputer.group_medians_["temperature"], expected, check_names=False
    )
    assert imputer.global_medians_["temperature"] == datasets.X_train["temperature"].median()
    assert len(imputer.group_medians_) == 50


def test_real_medians_differ_from_full_dataset_medians(datasets):
    """The old cleaning-step medians used all rows; the fitted ones must not."""
    imputer = GroupMedianImputer().fit(datasets.X_train)
    X_all = pd.concat([datasets.X_train, datasets.X_val, datasets.X_test])
    full = X_all.groupby("machine_id")["temperature"].median()
    assert not np.allclose(imputer.group_medians_["temperature"], full.loc[imputer.group_medians_.index])


def test_real_data_has_no_missing_temperature_after_imputation(datasets):
    imputer = GroupMedianImputer().fit(datasets.X_train)
    for X in (datasets.X_train, datasets.X_val, datasets.X_test):
        out = imputer.transform(X)
        assert out["temperature"].notna().all()
        observed = X["temperature"].notna()
        assert (out.loc[observed, "temperature"] == X.loc[observed, "temperature"]).all()
