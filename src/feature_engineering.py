"""Feature engineering stage: cleaned readings -> feature-engineered CSV.

Produces the same dataset as ``02_feature_engineering.ipynb`` without Jupyter:
the five engineered threshold features plus the chronological ``data_split``
column. Thresholds, split boundaries and paths come from
``config/modelling.yaml``; nothing is learned from the data here.

Usage (from the repository root)::

    python -m src.feature_engineering
    python -m src.feature_engineering --config path/to/other.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.modelling.config import ConfigError, load_config
from src.modelling.data import DataValidationError
from src.modelling.transformers import ThresholdFeatureEngineer


def split_boundaries(config: dict[str, Any]) -> tuple[float, float]:
    """Return the cumulative (train_end, validation_end) fractions, e.g. (0.70, 0.85)."""
    try:
        boundaries = config["split_boundaries"]
        train_end, validation_end = float(boundaries["train_end"]), float(boundaries["validation_end"])
    except (KeyError, TypeError, ValueError) as error:
        raise ConfigError("split_boundaries needs numeric train_end and validation_end.") from error
    if not 0.0 < train_end < validation_end < 1.0:
        raise ConfigError("split_boundaries must satisfy 0 < train_end < validation_end < 1.")
    return train_end, validation_end


def load_cleaned_data(path: str | Path, config: dict[str, Any]) -> pd.DataFrame:
    """Read the cleaned CSV with parsed timestamps and check it is usable."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Cleaned data not found: {path}\nRun `python src/clean_machine_readings.py` first."
        )

    columns = config["columns"]
    timestamp = columns["timestamp"]
    df = pd.read_csv(path)

    required = list(dict.fromkeys([*columns["model_inputs"], columns["target"], timestamp]))
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise DataValidationError(f"Required columns missing from {path.name}: {missing}")

    df[timestamp] = pd.to_datetime(df[timestamp], errors="coerce")
    if df[timestamp].isna().any():
        raise DataValidationError(
            "Some timestamps are missing or unparseable. Re-run the cleaning script."
        )
    return df


def add_threshold_features(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Add the five engineered features using the frozen thresholds."""
    thresholds = config["thresholds"]
    engineer = ThresholdFeatureEngineer(
        temperature_threshold=thresholds["temperature"],
        vibration_threshold=thresholds["vibration"],
    )
    return engineer.fit_transform(df)


def add_chronological_split(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Sort by time and label the earliest rows train, the next validation, the latest test."""
    columns, labels = config["columns"], config["splits"]
    train_end, validation_end = split_boundaries(config)

    ordered = df.sort_values(columns["timestamp"], kind="stable").reset_index(drop=True)
    n_rows = len(ordered)
    positions = np.arange(n_rows)
    ordered[columns["split"]] = np.select(
        [positions < int(n_rows * train_end), positions < int(n_rows * validation_end)],
        [labels["train"], labels["validation"]],
        default=labels["test"],
    )
    return ordered


def engineer_features(cleaned: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Return the cleaned columns + five engineered features + data_split (input not modified)."""
    return add_chronological_split(add_threshold_features(cleaned, config), config)


def run_feature_engineering(config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Read the cleaned CSV, write the feature-engineered CSV and return its data."""
    config = config if config is not None else load_config()
    paths = config["paths"]
    if "cleaned_csv" not in paths:
        raise ConfigError("paths.cleaned_csv is required.")

    featured = engineer_features(load_cleaned_data(paths["cleaned_csv"], config), config)
    featured.to_csv(paths["feature_engineered_csv"], index=False)
    return featured


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Build the feature-engineered dataset.")
    parser.add_argument("--config", default=None, help="Path to a modelling YAML config.")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    featured = run_feature_engineering(config)
    print(f"Feature-engineered data: {featured.shape[0]:,} rows x {featured.shape[1]} columns")
    for label, count in featured[config["columns"]["split"]].value_counts(sort=False).items():
        print(f"  {label:<10} {count:>7,} rows")
    print(f"Saved to: {config['paths']['feature_engineered_csv']}")


if __name__ == "__main__":
    main()
