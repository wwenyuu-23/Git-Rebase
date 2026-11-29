"""scikit-learn compatible transformers for leakage-safe preprocessing.

All transformers take and return pandas DataFrames so column names are kept
through the pipeline (needed for feature-set selection and later for
permutation importance by feature name).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def _require_dataframe(X, owner: str) -> pd.DataFrame:
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"{owner} expects a pandas DataFrame, got {type(X).__name__}.")
    return X


def _require_columns(X: pd.DataFrame, columns: Sequence[str], owner: str) -> None:
    missing = [col for col in columns if col not in X.columns]
    if missing:
        raise ValueError(f"{owner}: input is missing required columns {missing}.")


class GroupMedianImputer(TransformerMixin, BaseEstimator):
    """Fill missing values with the median of the same group, learned at ``fit``.

    ``fit`` learns, from the data it is given (the training split only):

    * ``group_medians_`` - the median of each column for every group
      (e.g. each ``machine_id``), ignoring missing values;
    * ``global_medians_`` - the median of each column over all fitted rows,
      used as a fallback.

    ``transform`` fills each missing value with its group's learned median. The
    global median is used when the group was not seen during ``fit``, when the
    group had no observed values, or when the group identifier itself is
    missing. Nothing is learned during ``transform``, so validation and test
    data cannot influence the fitted values.

    Parameters
    ----------
    group_col : str
        Column used only to look up the group (``machine_id``).
    columns : sequence of str
        Columns to impute.
    drop_group : bool
        Drop ``group_col`` from the output (default True) so the identifier
        never reaches the model.
    """

    def __init__(self, group_col: str = "machine_id",
                 columns: Sequence[str] = ("temperature",), drop_group: bool = True):
        self.group_col = group_col
        self.columns = columns
        self.drop_group = drop_group

    def fit(self, X, y=None):
        X = _require_dataframe(X, type(self).__name__)
        columns = list(self.columns)
        _require_columns(X, [self.group_col, *columns], type(self).__name__)

        global_medians = X[columns].median()
        all_missing = global_medians[global_medians.isna()].index.tolist()
        if all_missing:
            raise ValueError(
                f"{type(self).__name__}: cannot fit - every value is missing in {all_missing}."
            )

        self.global_medians_ = global_medians
        self.group_medians_ = X.groupby(self.group_col, dropna=True)[columns].median()
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "global_medians_")
        X = _require_dataframe(X, type(self).__name__)
        if list(X.columns) != list(self.feature_names_in_):
            raise ValueError(
                f"{type(self).__name__}: columns differ from those seen in fit. "
                f"Expected {list(self.feature_names_in_)}, got {list(X.columns)}."
            )

        X = X.copy()
        for col in self.columns:
            # Unseen or missing group ids map to NaN and then fall back to the global median.
            fill_values = X[self.group_col].map(self.group_medians_[col])
            fill_values = fill_values.fillna(self.global_medians_[col])
            X[col] = X[col].fillna(fill_values)

        if self.drop_group:
            X = X.drop(columns=self.group_col)
        return X

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        names = [name for name in self.feature_names_in_
                 if not (self.drop_group and name == self.group_col)]
        return np.asarray(names, dtype=object)


class ThresholdFeatureEngineer(TransformerMixin, BaseEstimator):
    """Recreate the five engineered features of ``02_feature_engineering.ipynb``.

    Stateless: ``fit`` only records the input columns; nothing is learned from
    the data. The thresholds are the frozen values selected on train/validation
    in the feature engineering notebook (passed in from config). Formulas are
    identical to the notebook (Stage 3)::

        high_temperature     = int(temperature > T)
        temperature_excess   = max(temperature - T, 0)
        high_vibration       = int(vibration_abs > V)
        vibration_excess     = max(vibration_abs - V, 0)
        combined_sensor_risk = high_temperature * high_vibration

    Must run AFTER imputation: a missing temperature would silently compare as
    "not above the threshold", so missing inputs raise an error instead.
    """

    ENGINEERED_FEATURES = (
        "high_temperature", "temperature_excess", "high_vibration",
        "vibration_excess", "combined_sensor_risk",
    )

    def __init__(self, temperature_threshold: float, vibration_threshold: float,
                 temperature_col: str = "temperature", vibration_col: str = "vibration_abs"):
        self.temperature_threshold = temperature_threshold
        self.vibration_threshold = vibration_threshold
        self.temperature_col = temperature_col
        self.vibration_col = vibration_col

    def fit(self, X, y=None):
        X = _require_dataframe(X, type(self).__name__)
        _require_columns(X, [self.temperature_col, self.vibration_col], type(self).__name__)
        clashes = [name for name in self.ENGINEERED_FEATURES if name in X.columns]
        if clashes:
            raise ValueError(f"{type(self).__name__}: input already contains {clashes}.")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "feature_names_in_")
        X = _require_dataframe(X, type(self).__name__)
        _require_columns(X, [self.temperature_col, self.vibration_col], type(self).__name__)

        inputs = X[[self.temperature_col, self.vibration_col]]
        if inputs.isna().any().any():
            raise ValueError(
                f"{type(self).__name__}: {self.temperature_col}/{self.vibration_col} contain "
                "missing values - impute them before engineering features."
            )

        temperature = X[self.temperature_col]
        vibration = X[self.vibration_col]
        T, V = self.temperature_threshold, self.vibration_threshold

        X = X.copy()
        X["high_temperature"] = (temperature > T).astype(int)
        X["temperature_excess"] = (temperature - T).clip(lower=0)
        X["high_vibration"] = (vibration > V).astype(int)
        X["vibration_excess"] = (vibration - V).clip(lower=0)
        X["combined_sensor_risk"] = X["high_temperature"] * X["high_vibration"]
        return X

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        return np.asarray([*self.feature_names_in_, *self.ENGINEERED_FEATURES], dtype=object)


class ColumnSelector(TransformerMixin, BaseEstimator):
    """Keep only the given columns, in the given order (e.g. feature set A, B or C)."""

    def __init__(self, columns: Sequence[str]):
        self.columns = columns

    def fit(self, X, y=None):
        X = _require_dataframe(X, type(self).__name__)
        _require_columns(X, list(self.columns), type(self).__name__)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "feature_names_in_")
        X = _require_dataframe(X, type(self).__name__)
        _require_columns(X, list(self.columns), type(self).__name__)
        return X[list(self.columns)].copy()

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        return np.asarray(list(self.columns), dtype=object)
