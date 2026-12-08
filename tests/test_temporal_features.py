"""Tests for the experimental lag and rolling features: values, machine grouping and no look-ahead."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.modelling.experiments import build_candidate
from src.modelling.temporal_features import add_temporal_features

NAN = np.nan


def readings(temperature, vibration=None, machine=1, start="2025-01-01") -> pd.DataFrame:
    """One machine's readings, 30 minutes apart."""
    n = len(temperature)
    return pd.DataFrame({
        "timestamp": pd.date_range(start, periods=n, freq="30min"),
        "machine_id": machine,
        "temperature": np.asarray(temperature, dtype=float),
        "vibration_abs": np.asarray(vibration if vibration is not None else np.arange(n) + 1, dtype=float),
        "maintenance_required": 0,
    })


def fleet(n: int = 60, seed: int = 0) -> pd.DataFrame:
    """Three machines with interleaved readings in time order and some missing temperatures."""
    rng = np.random.default_rng(seed)
    parts = [readings(rng.normal(75, 10, n), rng.uniform(20, 90, n), machine, f"2025-01-01 00:0{machine}")
             for machine in (1, 2, 3)]
    df = pd.concat(parts).sort_values("timestamp").reset_index(drop=True)
    df.loc[rng.random(len(df)) < 0.15, "temperature"] = NAN
    return df


def new_columns(df: pd.DataFrame, config) -> pd.DataFrame:
    result = add_temporal_features(df, config)
    return result[[col for col in result.columns if col not in df.columns]]


def check(values: pd.Series, expected) -> None:
    np.testing.assert_allclose(values.to_numpy(), expected, equal_nan=True)


# --- Values ------------------------------------------------------------------------

def test_lag_features(config):
    result = new_columns(readings([70, 72, 75, 71]), config)
    check(result["temperature_lag_1"], [NAN, 70, 72, 75])
    check(result["temperature_lag_2"], [NAN, NAN, 70, 72])
    check(result["vibration_abs_lag_1"], [NAN, 1, 2, 3])


def test_rolling_windows_have_the_stated_length(config):
    values = list(range(1, 13))
    result = new_columns(readings(values), config)
    for window in (5, 10):
        expected = [np.mean(values[max(0, i - window + 1): i + 1]) for i in range(len(values))]
        check(result[f"temperature_mean_{window}"], expected)
    check(result["temperature_max_5"], values)
    check(result["temperature_std_5"], [NAN] + [np.std(values[max(0, i - 4): i + 1], ddof=1) for i in range(1, 12)])


def test_old_peak_leaves_the_rolling_maximum(config):
    result = new_columns(readings([100, 70, 70, 70, 70, 70]), config)
    check(result["temperature_max_5"], [100, 100, 100, 100, 100, 70])


def test_change_and_trend_features(config):
    values = [70, 74, 71] + [80] * 9
    result = new_columns(readings(values), config)
    check(result["temperature_change"].head(4), [NAN, 4, -3, 9])
    check(result["temperature_trend"], result["temperature_mean_5"] - result["temperature_mean_10"])
    assert result["temperature_trend"].iloc[7] > 0             # recent readings are hotter


def test_interaction_features(config):
    result = new_columns(readings([90, 45, 99], [40, 88, 8]), config)
    check(result["temperature_x_vibration"], [3600, 3960, 792])
    check(result["closest_to_limit"], [1.0, 1.1, 1.1])         # limits are 90 and 80


# --- No future readings, target or other machines ----------------------------------

@pytest.mark.parametrize("cut", [1, 2, 7, 90, 179])
def test_removing_later_readings_changes_nothing(config, cut):
    df = fleet()
    pd.testing.assert_frame_equal(new_columns(df, config).iloc[:cut], new_columns(df.iloc[:cut], config))


def test_changing_later_readings_changes_nothing_earlier(config):
    df = fleet()
    before = new_columns(df, config)
    changed = df.copy()
    changed.loc[100:, ["temperature", "vibration_abs"]] = 999.0
    after = new_columns(changed, config)
    pd.testing.assert_frame_equal(after.loc[:99], before.loc[:99])
    assert not after.loc[100:].equals(before.loc[100:])        # the change itself is visible


def test_validation_rows_cannot_change_training_features(config):
    df = fleet()
    train = df.iloc[:126]
    pd.testing.assert_frame_equal(new_columns(df, config).loc[train.index], new_columns(train, config))


def test_validation_rows_use_the_same_machines_training_history(config):
    df = fleet()
    first = df.iloc[126:].drop_duplicates("machine_id").index[0]
    machine = df.loc[first, "machine_id"]
    last_vibration = df.loc[(df.index < 126) & (df["machine_id"] == machine), "vibration_abs"].iloc[-1]
    assert new_columns(df, config).loc[first, "vibration_abs_lag_1"] == last_vibration


def test_target_is_not_used(config):
    df = fleet()
    pd.testing.assert_frame_equal(new_columns(df, config),
                                  new_columns(df.assign(maintenance_required=1), config))


def test_machines_are_never_mixed(config):
    """Each machine gets the same features as when it is processed alone."""
    df = fleet()
    together = new_columns(df, config)
    for _, alone in df.groupby("machine_id"):
        pd.testing.assert_frame_equal(together.loc[alone.index], new_columns(alone, config))
    assert together.loc[df.groupby("machine_id").head(1).index, "vibration_abs_lag_1"].isna().all()


# --- Order of the rows -------------------------------------------------------------

def test_shuffled_input_gets_the_same_features_and_keeps_its_order(config):
    df = fleet()
    shuffled = df.sample(frac=1, random_state=1)
    result = add_temporal_features(shuffled, config)
    assert list(result.index) == list(shuffled.index)
    pd.testing.assert_frame_equal(result.loc[df.index], add_temporal_features(df, config))


def test_every_row_is_kept_and_the_input_is_unchanged(config):
    df = fleet()
    original = df.copy()
    result = add_temporal_features(df, config)
    pd.testing.assert_frame_equal(result[df.columns.tolist()], original)
    pd.testing.assert_frame_equal(df, original)


# --- Missing values and boundaries -------------------------------------------------

def test_missing_temperatures(config):
    result = new_columns(readings([70, NAN, 74, NAN, NAN, NAN, NAN, NAN]), config)
    check(result["temperature_lag_1"], [NAN, 70, NAN, 74, NAN, NAN, NAN, NAN])     # not filled from further back
    check(result["temperature_change"], [NAN] * 8)                                 # needs both readings
    check(result["temperature_mean_5"], [70, 70, 72, 72, 72, 74, 74, NAN])         # observed values only
    assert result["closest_to_limit"].isna().tolist() == [False, True, False] + [True] * 5
    assert result["vibration_abs_mean_5"].notna().all()                            # other sensor unaffected


def test_all_temperatures_missing(config):
    result = new_columns(readings([NAN] * 6), config)
    assert result.filter(like="temperature").isna().all().all()


def test_machine_with_a_single_reading(config):
    result = new_columns(readings([80], [40]), config).iloc[0]
    assert result["temperature_mean_5"] == result["temperature_max_5"] == 80
    assert result["temperature_trend"] == 0
    assert result[["temperature_lag_1", "temperature_lag_2", "temperature_std_5", "temperature_change"]].isna().all()


def test_empty_history_is_filled_with_training_medians_only(config):
    """Validation rows pass through the pipeline without changing what it learned."""
    df = fleet(200).assign(vibration=lambda d: d["vibration_abs"], humidity=50.0, pressure=3.0,
                           energy_consumption=2.0, temperature_missing=lambda d: d["temperature"].isna().astype(int))
    full = add_temporal_features(df, config)
    y = (full["vibration_abs"] > 70).astype(int)
    columns = ["temperature", "vibration_abs", "temperature_lag_1"]
    inputs = [*config["columns"]["model_inputs"], "temperature_lag_1"]
    train, later = full.iloc[:400][inputs], full.iloc[400:][inputs].copy()
    pipeline = build_candidate("logistic_regression", columns, config, fill_missing=True).fit(train, y.iloc[:400])
    learned = pipeline.named_steps["fill"].statistics_.copy()
    assert learned[2] == pytest.approx(train["temperature_lag_1"].median())

    later["temperature_lag_1"] = NAN
    assert not np.isnan(pipeline.predict_proba(later)).any()
    np.testing.assert_array_equal(pipeline.named_steps["fill"].statistics_, learned)


@pytest.mark.parametrize("column", ["machine_id", "timestamp", "temperature", "vibration_abs"])
def test_missing_column_is_refused(config, column):
    with pytest.raises(ValueError, match=column):
        add_temporal_features(fleet().drop(columns=column), config)


def test_duplicate_index_is_refused(config):
    df = fleet()
    with pytest.raises(ValueError, match="index must be unique"):
        add_temporal_features(pd.concat([df, df]), config)
