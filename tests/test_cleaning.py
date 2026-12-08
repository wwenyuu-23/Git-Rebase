"""Tests for src/clean_machine_readings.py: cleaning rules, file handling and script use."""

from __future__ import annotations

import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.clean_machine_readings import EXPECTED_COLUMNS, clean_readings, run_cleaning
from src.modelling.config import REPO_ROOT

SCRIPT = REPO_ROOT / "src" / "clean_machine_readings.py"
NEW_COLUMNS = ["temperature_missing", "vibration_abs"]


@pytest.fixture
def raw():
    """Machine 1 has one missing temperature; machine 2 has no temperatures at all."""
    return pd.DataFrame({
        "timestamp": ["1/1/2025 0:00", "15/1/2025 19:33", "2/3/2025 0:02", "2/3/2025 0:03"],
        "machine_id": [1, 1, 1, 2],
        "temperature": [60.0, np.nan, 80.0, np.nan],
        "vibration": [-95.0, 50.0, 110.0, -1.0],
        "humidity": [40.0, 41.0, 42.0, 43.0],
        "pressure": [3.0, 3.1, 3.2, 3.3],
        "energy_consumption": [1.0, 1.1, 1.2, 1.3],
        "machine_status": [0, 1, 2, 1],
        "anomaly_flag": [0, 0, 1, 0],
        "predicted_remaining_life": [100, 90, 10, 80],
        "failure_type": ["Normal", "Normal", "Overheating", "Normal"],
        "downtime_risk": [0.0, 0.0, 1.0, 0.0],
        "maintenance_required": [0, 0, 1, 0],
    })


@pytest.fixture(scope="module")
def cleaned_full(raw_frame):
    return clean_readings(raw_frame)


# --- Cleaning rules ----------------------------------------------------------------

def test_input_is_not_mutated(raw):
    original = raw.copy(deep=True)
    clean_readings(raw)
    pd.testing.assert_frame_equal(raw, original)


def test_columns_are_the_originals_plus_two_new_ones(raw):
    assert list(clean_readings(raw).columns) == EXPECTED_COLUMNS + NEW_COLUMNS


def test_missing_indicator_is_recorded_before_imputation(raw):
    cleaned = clean_readings(raw)
    assert cleaned["temperature_missing"].tolist() == [0, 1, 0, 1]
    assert cleaned["temperature"].notna().all()


def test_temperature_uses_machine_median_then_overall_median(raw):
    # Machine 1 observes 60 and 80 (median 70). Machine 2 has no readings, so it
    # gets the overall median of the values filled so far (60, 70, 80).
    assert clean_readings(raw)["temperature"].tolist() == [60.0, 70.0, 80.0, 70.0]


def test_each_machine_gets_its_own_median(raw):
    raw["machine_id"] = [1, 1, 2, 2]
    assert clean_readings(raw)["temperature"].tolist() == [60.0, 60.0, 80.0, 80.0]


def test_vibration_is_kept_and_its_magnitude_added(raw):
    cleaned = clean_readings(raw)
    assert cleaned["vibration"].tolist() == [-95.0, 50.0, 110.0, -1.0]
    assert cleaned["vibration_abs"].tolist() == [95.0, 50.0, 110.0, 1.0]


def test_timestamps_are_parsed_day_first(raw):
    assert clean_readings(raw)["timestamp"].tolist() == [
        pd.Timestamp(2025, 1, 1, 0, 0), pd.Timestamp(2025, 1, 15, 19, 33),
        pd.Timestamp(2025, 3, 2, 0, 2), pd.Timestamp(2025, 3, 2, 0, 3),
    ]


def test_invalid_timestamp_becomes_nat_and_the_row_is_kept(raw):
    raw.loc[0, "timestamp"] = "not a date"
    cleaned = clean_readings(raw)
    assert len(cleaned) == len(raw) and cleaned["timestamp"].isna().sum() == 1


def test_only_exact_duplicates_are_dropped(raw):
    repeated_key = raw.iloc[[0]].assign(humidity=99.0)       # same machine + time, other values
    df = pd.concat([raw, raw.iloc[[2]], repeated_key], ignore_index=True)
    cleaned = clean_readings(df)
    assert len(cleaned) == len(raw) + 1
    assert 99.0 in cleaned["humidity"].tolist()


def test_missing_column_is_rejected(raw):
    with pytest.raises(ValueError, match="Expected columns missing.*humidity"):
        clean_readings(raw.drop(columns="humidity"))


# --- Full dataset ------------------------------------------------------------------

def test_full_dataset_cleaning_results(cleaned_full, raw_frame):
    assert cleaned_full.shape == (100_000, 15)
    assert cleaned_full.isna().sum().sum() == 0
    assert cleaned_full["temperature_missing"].sum() == 14_000
    assert cleaned_full["timestamp"].min() == pd.Timestamp(2025, 1, 1, 0, 0)
    assert cleaned_full["timestamp"].max() == pd.Timestamp(2025, 3, 11, 10, 39)

    untouched = [c for c in EXPECTED_COLUMNS if c not in ("timestamp", "temperature")]
    pd.testing.assert_frame_equal(cleaned_full[untouched], raw_frame[untouched])

    medians = raw_frame["machine_id"].map(raw_frame.groupby("machine_id")["temperature"].median())
    expected = raw_frame["temperature"].fillna(medians)
    pd.testing.assert_series_equal(cleaned_full["temperature"], expected)


def test_full_dataset_matches_existing_cleaned_csv(cleaned_full):
    path = REPO_ROOT / "data" / "cleaned_machine_readings.csv"
    if not path.is_file():
        pytest.skip(f"{path.name} not found - run src/clean_machine_readings.py first.")
    existing = pd.read_csv(path, parse_dates=["timestamp"])
    pd.testing.assert_frame_equal(cleaned_full, existing, check_dtype=False)


# --- Files and script use ----------------------------------------------------------

def test_run_cleaning_writes_csv_and_report(raw, tmp_path):
    source, output, report = tmp_path / "raw.csv", tmp_path / "clean.csv", tmp_path / "report.txt"
    raw.to_csv(source, index=False)
    before = source.read_bytes()

    result = run_cleaning(source, output, report)

    assert source.read_bytes() == before
    saved = pd.read_csv(output, parse_dates=["timestamp"])
    pd.testing.assert_frame_equal(saved, result, check_dtype=False)
    text = report.read_text(encoding="utf-8")
    positions = [text.index(f"STEP {i} - ") for i in range(1, 12)]
    assert positions == sorted(positions)
    assert "Fallback applied" in text                        # machine 2 has no temperatures


def test_run_cleaning_rejects_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError, match="Input file not found"):
        run_cleaning(tmp_path / "none.csv", tmp_path / "out.csv", tmp_path / "report.txt")


def test_run_cleaning_refuses_to_overwrite_the_input(raw, tmp_path):
    source = tmp_path / "raw.csv"
    raw.to_csv(source, index=False)
    with pytest.raises(ValueError, match="must not be overwritten"):
        run_cleaning(source, source, tmp_path / "report.txt")


def test_script_runs_by_path_without_project_imports(raw, tmp_path):
    """The notebooks run the file directly. A lone copy outside the repo must still
    work, which fails if the script ever imports another project module."""
    (tmp_path / "src").mkdir()
    (tmp_path / "data").mkdir()
    script = shutil.copy(SCRIPT, tmp_path / "src")
    raw.to_csv(tmp_path / "data" / "proj_machine_readings.csv", index=False)

    run = subprocess.run([sys.executable, str(script)], cwd=tmp_path,
                         capture_output=True, text=True, timeout=120)

    assert run.returncode == 0, run.stderr
    assert len(pd.read_csv(tmp_path / "data" / "cleaned_machine_readings.csv")) == len(raw)
    assert (tmp_path / "data" / "data_cleaning_output.txt").is_file()
