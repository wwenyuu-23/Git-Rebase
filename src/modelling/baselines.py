"""Rule-based baseline classifier.

The ``DummyClassifier`` baselines come straight from scikit-learn and are
assembled in :mod:`src.modelling.models`; only the threshold rule needs a
custom estimator.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from .transformers import _require_columns, _require_dataframe


class ThresholdRuleClassifier(ClassifierMixin, BaseEstimator):
    """Predict maintenance when ``temperature > T`` OR ``vibration_abs > V``.

    This is the rule selected on train/validation in
    ``02_feature_engineering.ipynb`` (Stage 2). It learns nothing: ``fit`` only
    records the classes and input columns.

    It deliberately has no ``predict_proba``. The rule produces a single
    operating point (one precision/recall pair), so it is compared with the
    models at that point rather than being given an artificial probability
    score.

    It must be placed after the preprocessing pipeline so that it sees
    train-fitted imputed temperatures. It only reads the two sensor columns,
    never the target or leakage columns.
    """

    def __init__(self, temperature_threshold: float, vibration_threshold: float,
                 temperature_col: str = "temperature", vibration_col: str = "vibration_abs"):
        self.temperature_threshold = temperature_threshold
        self.vibration_threshold = vibration_threshold
        self.temperature_col = temperature_col
        self.vibration_col = vibration_col

    def fit(self, X, y=None):
        X = _require_dataframe(X, type(self).__name__)
        _require_columns(X, [self.temperature_col, self.vibration_col], type(self).__name__)
        self.classes_ = np.array([0, 1])
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        check_is_fitted(self, "classes_")
        X = _require_dataframe(X, type(self).__name__)
        _require_columns(X, [self.temperature_col, self.vibration_col], type(self).__name__)
        values = X[[self.temperature_col, self.vibration_col]]
        if values.isna().any().any():
            raise ValueError(f"{type(self).__name__}: missing sensor values - impute them first.")
        fires = (values[self.temperature_col] > self.temperature_threshold) | (
            values[self.vibration_col] > self.vibration_threshold
        )
        return fires.astype(int).to_numpy()
