"""Tests for src/modelling/data.py: splits, ordering, NaN restoration, X/y separation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.modelling.data import (
    DataValidationError,
    build_xy,
    restore_missing_temperature,
    split_by_data_split,
)

EXPECTED_SIZES = {"train": 70_000, "validation": 15_000, "test": 15_000}


# --- 1. Split sizes -------------------------------------------------------------

def test_split_sizes_match_feature_engineering_notebook(datasets):
    assert len(datasets.X_train) == len(datasets.y_train) == EXPECTED_SIZES["train"]
    assert len(datasets.X_val) == len(datasets.y_val) == EXPECTED_SIZES["validation"]
    assert len(datasets.X_test) == len(datasets.y_test) == EXPECTED_SIZES["test"]


def test_splits_are_disjoint_and_cover_every_row(datasets, fe_frame):
    indices = [set(datasets.X_train.index), set(datasets.X_val.index), set(datasets.X_test.index)]
    assert not (indices[0] & indices[1] or indices[0] & indices[2] or indices[1] & indices[2])
    assert set.union(*indices) == set(fe_frame.index)


# --- 2. Chronological ordering --------------------------------------------------

def test_splits_are_chronological(datasets, config):
    ts = config["columns"]["timestamp"]
    train, val, test = (datasets.frames[name][ts] for name in ("train", "validation", "test"))
    assert train.max() < val.min()
    assert val.max() < test.min()
    for part in (train, val, test):
        assert part.is_monotonic_increasing


def test_split_rejects_non_chronological_labels(config):
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(["2025-01-01 00:00", "2025-01-01 00:01",
                                     "2025-01-01 00:02", "2025-01-01 00:03"]),
        # validation row placed BEFORE a training row -> must be rejected
        "data_split": ["validation", "train", "test", "test"],
    })
    with pytest.raises(DataValidationError, match="not chronological"):
        split_by_data_split(df, config)


def test_split_rejects_empty_split(config):
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(["2025-01-01 00:00", "2025-01-01 00:01"]),
        "data_split": ["train", "test"],
    })
    with pytest.raises(DataValidationError, match="validation split is empty"):
        split_by_data_split(df, config)


# --- 3. Missing temperature restoration -----------------------------------------

def test_restored_nans_match_missing_indicator(datasets):
    for X in (datasets.X_train, datasets.X_val, datasets.X_test):
        assert (X["temperature"].isna() == (X["temperature_missing"] == 1)).all()
    total_nan = sum(int(X["temperature"].isna().sum())
                    for X in (datasets.X_train, datasets.X_val, datasets.X_test))
    assert total_nan == 14_000


def test_restored_nans_match_raw_dataset(datasets, raw_frame):
    """NaN positions and observed values must equal the original raw CSV."""
    X_all = pd.concat([datasets.X_train, datasets.X_val, datasets.X_test]).sort_index()
    raw_temp = raw_frame["temperature"]
    assert (X_all["temperature"].isna().to_numpy() == raw_temp.isna().to_numpy()).all()
    observed = raw_temp.notna().to_numpy()
    np.testing.assert_allclose(X_all["temperature"].to_numpy()[observed], raw_temp.to_numpy()[observed])


def test_restore_keeps_indicator_and_does_not_mutate_input(config):
    df = pd.DataFrame({"temperature": [75.0, 74.0, 80.0], "temperature_missing": [0, 1, 0]})
    original = df.copy()
    restored = restore_missing_temperature(df, config)
    assert restored["temperature"].isna().tolist() == [False, True, False]
    assert restored["temperature_missing"].tolist() == [0, 1, 0]
    pd.testing.assert_frame_equal(df, original)


def test_restore_rejects_invalid_indicator(config):
    df = pd.DataFrame({"temperature": [75.0, 74.0], "temperature_missing": [0, 2]})
    with pytest.raises(DataValidationError):
        restore_missing_temperature(df, config)


# --- 8. Exclusion of target and leakage columns ---------------------------------

def test_x_excludes_target_timestamp_split_and_leakage(datasets, config):
    cols = config["columns"]
    forbidden = set(cols["leakage"]) | {cols["target"], cols["timestamp"], cols["split"]}
    for X in (datasets.X_train, datasets.X_val, datasets.X_test):
        assert not forbidden & set(X.columns)
        assert list(X.columns) == cols["model_inputs"]


def test_x_excludes_precomputed_engineered_columns(datasets, config):
    """Engineered columns must be rebuilt by the pipeline, not read from the CSV."""
    for X in (datasets.X_train, datasets.X_val, datasets.X_test):
        assert not set(config["columns"]["engineered"]) & set(X.columns)


def test_y_is_binary_target_aligned_with_x(datasets, fe_frame):
    for X, y in ((datasets.X_train, datasets.y_train), (datasets.X_val, datasets.y_val),
                 (datasets.X_test, datasets.y_test)):
        assert X.index.equals(y.index)
        assert set(y.unique()) <= {0, 1}
        assert (y == fe_frame.loc[y.index, "maintenance_required"]).all()


def test_build_xy_rejects_non_binary_target(config):
    df = pd.DataFrame({c: [0.0, 0.0] for c in config["columns"]["model_inputs"]})
    df["maintenance_required"] = [0, 3]
    with pytest.raises(DataValidationError):
        build_xy(df, config)
