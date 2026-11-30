"""Helpers for validation error analysis (false positives / false negatives).

These functions only describe predictions that have already been made; they
fit nothing. Sensor regions use the frozen thresholds from config
(temperature > 90, vibration_abs > 80) applied to the pipeline's IMPUTED
temperature, i.e. exactly the values the models saw.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

OUTCOMES = ("TP", "FP", "FN", "TN")
REGIONS = ("both high", "high temperature only", "high vibration only", "normal range")


def outcome_labels(y_true, y_pred) -> pd.Series:
    """Label every prediction TP / FP / FN / TN (positive class = maintenance required)."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    labels = np.select(
        [(y_true == 1) & (y_pred == 1), (y_true == 0) & (y_pred == 1), (y_true == 1) & (y_pred == 0)],
        ["TP", "FP", "FN"], default="TN",
    )
    return pd.Series(labels, name="outcome")


def sensor_region(temperature: pd.Series, vibration_abs: pd.Series, config: dict[str, Any]) -> pd.Series:
    """Which threshold region a reading falls in (strict ">" as in the feature engineering)."""
    if temperature.isna().any() or vibration_abs.isna().any():
        raise ValueError("Use imputed temperature (no missing values) to assign sensor regions.")
    high_t = temperature.to_numpy() > config["thresholds"]["temperature"]
    high_v = vibration_abs.to_numpy() > config["thresholds"]["vibration"]
    region = np.select([high_t & high_v, high_t, high_v], list(REGIONS[:3]), default=REGIONS[3])
    return pd.Series(region, index=temperature.index, name="sensor_region")


def outcome_by_region(outcomes: pd.Series, regions: pd.Series) -> pd.DataFrame:
    """Counts of each outcome within each sensor region (all regions and outcomes always shown)."""
    table = pd.crosstab(pd.Categorical(regions, categories=REGIONS),
                        pd.Categorical(outcomes, categories=OUTCOMES), dropna=False)
    table.index.name, table.columns.name = "sensor_region", "outcome"
    return table


__all__ = ["OUTCOMES", "REGIONS", "outcome_by_region", "outcome_labels", "sensor_region"]
