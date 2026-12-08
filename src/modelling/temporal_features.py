"""Experimental features from a machine's past readings (not used by the final model).

Leakage rules:

* every lag and window is computed within one machine, in time order;
* a row uses only its own reading and earlier ones, never later ones;
* only sensor columns are read, never the target or the derived leakage columns.

Windows count readings, not minutes (a machine is read about every 35 minutes). A
temperature that was missing stays missing here, so windows use observed values only.
No rows are dropped: where there is no history yet the value is NaN, and the
model pipeline fills it with a median learned from its training rows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

SENSORS = ("temperature", "vibration_abs")
SHORT_WINDOW, LONG_WINDOW = 5, 10


def add_temporal_features(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Return ``df`` (same rows, order and index) with the experimental columns added.

    Pass consecutive splits together, so the first validation rows can use the
    same machine's earlier training readings, as they could in real use.
    """
    columns, limits = config["columns"], config["thresholds"]
    group, timestamp = columns["group"], columns["timestamp"]
    missing = [col for col in (group, timestamp, *SENSORS) if col not in df.columns]
    if missing:
        raise ValueError(f"add_temporal_features: missing columns {missing}.")
    if not df.index.is_unique:
        raise ValueError("add_temporal_features: the index must be unique.")

    ordered = df.sort_values([group, timestamp], kind="stable")
    groups = ordered[group]
    new = pd.DataFrame(index=ordered.index)

    for sensor in SENSORS:
        values = ordered[sensor]
        by_machine = values.groupby(groups)
        for lag in (1, 2):
            new[f"{sensor}_lag_{lag}"] = by_machine.shift(lag)
        for window in (SHORT_WINDOW, LONG_WINDOW):
            new[f"{sensor}_mean_{window}"] = _rolling(by_machine, window, "mean")
        new[f"{sensor}_max_{SHORT_WINDOW}"] = _rolling(by_machine, SHORT_WINDOW, "max")
        new[f"{sensor}_std_{SHORT_WINDOW}"] = _rolling(by_machine, SHORT_WINDOW, "std")
        new[f"{sensor}_change"] = values - new[f"{sensor}_lag_1"]
        # Positive when the latest readings are above the longer average.
        new[f"{sensor}_trend"] = new[f"{sensor}_mean_{SHORT_WINDOW}"] - new[f"{sensor}_mean_{LONG_WINDOW}"]

    temperature, vibration = ordered["temperature"], ordered["vibration_abs"]
    new["temperature_x_vibration"] = temperature * vibration
    # Above 1 when either sensor is over its limit; unknown when temperature is missing.
    new["closest_to_limit"] = np.maximum(temperature / limits["temperature"], vibration / limits["vibration"])
    return df.join(new)


def _rolling(by_machine, window: int, statistic: str) -> pd.Series:
    """Statistic of the current and previous readings of each machine, aligned to the input rows."""
    result = getattr(by_machine.rolling(window, min_periods=2 if statistic == "std" else 1), statistic)()
    return result.droplevel(0)


__all__ = ["add_temporal_features"]
