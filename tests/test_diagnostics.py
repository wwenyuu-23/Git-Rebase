"""Tests for the error-analysis helpers."""

from __future__ import annotations

import pandas as pd
import pytest

from src.modelling.diagnostics import OUTCOMES, REGIONS, outcome_by_region, outcome_labels, sensor_region


def test_outcome_labels():
    labels = outcome_labels([1, 0, 1, 0], [1, 1, 0, 0])
    assert list(labels) == ["TP", "FP", "FN", "TN"]


def test_sensor_region_uses_strict_thresholds(config):
    temp = pd.Series([90.0, 90.01, 95.0, 70.0])
    vib = pd.Series([80.0, 50.0, 85.0, 80.01])
    assert list(sensor_region(temp, vib, config)) == [
        "normal range", "high temperature only", "both high", "high vibration only"]


def test_sensor_region_rejects_missing_temperature(config):
    with pytest.raises(ValueError, match="imputed"):
        sensor_region(pd.Series([float("nan")]), pd.Series([10.0]), config)


def test_outcome_by_region_has_every_cell():
    table = outcome_by_region(pd.Series(["TP", "FN"]), pd.Series(["both high", "normal range"]))
    assert list(table.index) == list(REGIONS) and list(table.columns) == list(OUTCOMES)
    assert table.to_numpy().sum() == 2 and table.loc["normal range", "FN"] == 1
