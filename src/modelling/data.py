"""Load the feature-engineered data and prepare leakage-safe train/validation/test sets.

The feature engineering notebook already assigned every row to a chronological
split (``data_split``: earliest 70% train, next 15% validation, latest 15% test).
This module respects that assignment; it never re-splits the data.

Missing temperatures were imputed during cleaning with per-machine medians
computed on the FULL dataset, which lets validation/test readings influence the
training data. To remove that leakage, :func:`restore_missing_temperature` puts
those values back to NaN (using ``temperature_missing``) so that imputation can
be re-fitted on training data only inside the preprocessing pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .config import load_config


class DataValidationError(ValueError):
    """Raised when the input data does not meet the modelling assumptions."""


@dataclass
class DatasetSplits:
    """Model inputs and targets for each chronological split.

    ``frames`` keeps the full rows of each split (including timestamps and the
    leakage columns) for later diagnostics such as error analysis. Those
    columns must never be passed to a model.
    """

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    frames: dict[str, pd.DataFrame] = field(repr=False, default_factory=dict)


def load_feature_engineered_data(config: dict[str, Any]) -> pd.DataFrame:
    """Read the feature-engineered CSV and check the columns the modelling code needs."""
    path = config["paths"]["feature_engineered_csv"]
    if not path.is_file():
        raise FileNotFoundError(
            f"Feature-engineered data not found: {path}\n"
            "Run `python src/clean_machine_readings.py`, then execute "
            "02_feature_engineering.ipynb to regenerate it."
        )

    columns = config["columns"]
    df = pd.read_csv(path)

    required = list(dict.fromkeys(
        columns["model_inputs"] + [columns["target"], columns["timestamp"], columns["split"]]
    ))
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise DataValidationError(f"Required columns missing from {path.name}: {missing}")

    df[columns["timestamp"]] = pd.to_datetime(df[columns["timestamp"]], errors="coerce")
    if df[columns["timestamp"]].isna().any():
        raise DataValidationError(
            "Some timestamps are missing or unparseable - the data may be stale. "
            "Re-run the cleaning script and the feature engineering notebook."
        )

    allowed_splits = set(config["splits"].values())
    unknown = set(df[columns["split"]].dropna().unique()) - allowed_splits
    if unknown or df[columns["split"]].isna().any():
        raise DataValidationError(
            f"Unexpected or missing {columns['split']} labels: {sorted(map(str, unknown))}"
        )
    return df


def restore_missing_temperature(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Return a copy where originally-missing temperatures are NaN again.

    The cleaning script recorded ``temperature_missing = 1`` before imputing, so
    the flag identifies exactly which values were filled in. The flag itself is
    kept unchanged as a candidate feature.
    """
    columns = config["columns"]
    value_col, flag_col = columns["imputed"], columns["missing_indicator"]

    flag = df[flag_col]
    if flag.isna().any() or not set(flag.unique()) <= {0, 1}:
        raise DataValidationError(f"{flag_col} must contain only 0 and 1.")

    restored = df.copy()
    restored.loc[flag == 1, value_col] = float("nan")
    return restored


def split_by_data_split(df: pd.DataFrame, config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Separate rows by the existing ``data_split`` labels and check they are chronological.

    Returns a dict with keys ``train``, ``validation`` and ``test``.
    """
    columns, labels = config["columns"], config["splits"]
    ts_col, split_col = columns["timestamp"], columns["split"]

    parts = {}
    for name in ("train", "validation", "test"):
        part = df[df[split_col] == labels[name]].copy()
        if part.empty:
            raise DataValidationError(f"The {name} split is empty.")
        parts[name] = part

    # Every training reading must come strictly before every validation reading,
    # and every validation reading strictly before every test reading.
    for earlier, later in (("train", "validation"), ("validation", "test")):
        if parts[earlier][ts_col].max() >= parts[later][ts_col].min():
            raise DataValidationError(
                f"Splits are not chronological: {earlier} ends at "
                f"{parts[earlier][ts_col].max()} but {later} starts at "
                f"{parts[later][ts_col].min()}."
            )
    return parts


def build_xy(df: pd.DataFrame, config: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series]:
    """Select the model input columns (X) and the target (y).

    X contains only ``columns.model_inputs``: never the target, timestamp,
    split label or leakage columns. ``machine_id`` is included only so the
    imputer can group by it; the imputer drops it.
    """
    columns = config["columns"]
    target = columns["target"]

    y = df[target]
    if y.isna().any() or not set(y.unique()) <= {0, 1}:
        raise DataValidationError(f"{target} must contain only 0 and 1.")

    X = df[columns["model_inputs"]].copy()
    return X, y.astype(int).copy()


def prepare_datasets(config: dict[str, Any] | None = None) -> DatasetSplits:
    """Load, restore, split and separate X / y in one call.

    No statistic is computed from the data here; all fitting happens later,
    inside the preprocessing pipeline, on the training split only.
    """
    config = config if config is not None else load_config()

    df = load_feature_engineered_data(config)
    df = restore_missing_temperature(df, config)
    parts = split_by_data_split(df, config)

    X_train, y_train = build_xy(parts["train"], config)
    X_val, y_val = build_xy(parts["validation"], config)
    X_test, y_test = build_xy(parts["test"], config)
    return DatasetSplits(X_train, y_train, X_val, y_val, X_test, y_test, frames=parts)
