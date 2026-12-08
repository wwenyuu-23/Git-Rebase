"""Tests for src/feature_engineering.py: features, chronological split and the output CSV."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
import yaml

from src import feature_engineering
from src.clean_machine_readings import clean_readings
from src.feature_engineering import (
    add_chronological_split,
    engineer_features,
    load_cleaned_data,
    run_feature_engineering,
    split_boundaries,
)
from src.modelling.config import ConfigError
from src.modelling.data import DataValidationError, prepare_datasets

ENGINEERED = ["high_temperature", "temperature_excess", "high_vibration",
              "vibration_excess", "combined_sensor_risk"]


@pytest.fixture(scope="module")
def cleaned(raw_frame):
    return clean_readings(raw_frame)


@pytest.fixture(scope="module")
def featured(cleaned, config):
    return engineer_features(cleaned, config)


@pytest.fixture
def tmp_config(cleaned, config, tmp_path):
    """Config whose input and output CSVs live in a temporary folder."""
    cfg = copy.deepcopy(config)
    cfg["paths"]["cleaned_csv"] = tmp_path / "cleaned.csv"
    cfg["paths"]["feature_engineered_csv"] = tmp_path / "featured.csv"
    cleaned.to_csv(cfg["paths"]["cleaned_csv"], index=False)
    return cfg


# --- Features ----------------------------------------------------------------------

def test_output_shape_and_column_order(featured, cleaned):
    assert featured.shape == (100_000, 21)
    assert list(featured.columns) == [*cleaned.columns, *ENGINEERED, "data_split"]
    assert featured.isna().sum().sum() == 0


def test_features_follow_the_notebook_formulas(featured):
    """Formulas and thresholds are written out again here, independently of the config."""
    temperature, vibration = featured["temperature"], featured["vibration_abs"]
    hot, shaking = temperature > 90, vibration > 80
    assert (featured["high_temperature"] == hot).all()
    assert (featured["high_vibration"] == shaking).all()
    assert (featured["combined_sensor_risk"] == (hot & shaking)).all()
    np.testing.assert_allclose(featured["temperature_excess"], np.maximum(temperature - 90, 0))
    np.testing.assert_allclose(featured["vibration_excess"], np.maximum(vibration - 80, 0))


def test_feature_counts_match_the_notebook(featured):
    """Counts reported in 02_feature_engineering.ipynb (Stage 3)."""
    assert featured["high_temperature"].sum() == 5_832
    assert featured["high_vibration"].sum() == 2_284
    assert featured["combined_sensor_risk"].sum() == 127


def test_original_columns_and_input_are_unchanged(cleaned, config):
    before = cleaned.copy(deep=True)
    out = engineer_features(cleaned, config)
    pd.testing.assert_frame_equal(cleaned, before)
    pd.testing.assert_frame_equal(out[cleaned.columns], before)       # rows already in time order


def test_matches_existing_csv(featured, fe_frame):
    """The CSV on disk is the notebook's output until this stage is run over it."""
    pd.testing.assert_frame_equal(featured, fe_frame, check_dtype=False)


# --- Chronological split -----------------------------------------------------------

def test_split_sizes_and_order(featured):
    assert featured["data_split"].value_counts().to_dict() == {
        "train": 70_000, "validation": 15_000, "test": 15_000}
    times = featured.groupby("data_split")["timestamp"].agg(["min", "max"])
    assert times.loc["train", "max"] < times.loc["validation", "min"]
    assert times.loc["validation", "max"] < times.loc["test", "min"]


def test_unsorted_rows_are_split_by_time_not_position(cleaned, config):
    sample = cleaned.iloc[:1000]
    shuffled = sample.sample(frac=1, random_state=0)
    pd.testing.assert_frame_equal(add_chronological_split(shuffled, config),
                                  add_chronological_split(sample, config))


def test_config_keeps_the_70_15_15_split(config):
    assert split_boundaries(config) == (0.70, 0.85)
    assert config["splits"] == {"train": "train", "validation": "validation", "test": "test"}


@pytest.mark.parametrize("bad", [
    None, {}, {"train_end": 0.7}, {"train_end": "x", "validation_end": 0.85},
    {"train_end": 0.85, "validation_end": 0.70}, {"train_end": 0.7, "validation_end": 1.0},
])
def test_invalid_boundaries_are_rejected(config, bad):
    with pytest.raises(ConfigError, match="split_boundaries"):
        split_boundaries({**config, "split_boundaries": bad})


# --- Input checks and files --------------------------------------------------------

def test_load_rejects_missing_file(config, tmp_path):
    with pytest.raises(FileNotFoundError, match="clean_machine_readings.py"):
        load_cleaned_data(tmp_path / "none.csv", config)


def test_load_rejects_missing_column(cleaned, config, tmp_path):
    path = tmp_path / "bad.csv"
    cleaned.head().drop(columns="vibration_abs").to_csv(path, index=False)
    with pytest.raises(DataValidationError, match="vibration_abs"):
        load_cleaned_data(path, config)


def test_load_rejects_bad_timestamp(cleaned, config, tmp_path):
    path = tmp_path / "bad.csv"
    cleaned.head().assign(timestamp="not a date").to_csv(path, index=False)
    with pytest.raises(DataValidationError, match="timestamps"):
        load_cleaned_data(path, config)


def test_missing_cleaned_path_is_rejected(config):
    cfg = copy.deepcopy(config)
    del cfg["paths"]["cleaned_csv"]
    with pytest.raises(ConfigError, match="cleaned_csv"):
        run_feature_engineering(cfg)


def test_config_paths_point_to_the_data_folder(config):
    assert config["paths"]["raw_csv"].name == "proj_machine_readings.csv"
    assert config["paths"]["cleaned_csv"].name == "cleaned_machine_readings.csv"
    assert config["paths"]["raw_csv"].is_absolute()


def test_saved_csv_is_accepted_by_the_modelling_loader(tmp_config, featured):
    result = run_feature_engineering(tmp_config)
    saved = pd.read_csv(tmp_config["paths"]["feature_engineered_csv"], parse_dates=["timestamp"])
    pd.testing.assert_frame_equal(saved, result, check_dtype=False)
    pd.testing.assert_frame_equal(saved, featured, check_dtype=False)

    data = prepare_datasets(tmp_config)
    assert (len(data.X_train), len(data.X_val), len(data.X_test)) == (70_000, 15_000, 15_000)


def test_command_line_uses_the_given_config(tmp_config, tmp_path, capsys):
    tmp_config["paths"] = {name: str(path) for name, path in tmp_config["paths"].items()}
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(tmp_config), encoding="utf-8")

    feature_engineering.main(["--config", str(config_path)])

    assert (tmp_path / "featured.csv").is_file()
    assert "100,000 rows x 21 columns" in capsys.readouterr().out
