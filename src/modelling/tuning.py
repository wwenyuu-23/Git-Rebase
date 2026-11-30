"""Chronological hyperparameter tuning on the TRAINING split (Stage 3).

Every candidate is the project's normal pipeline from ``build_model_pipeline``
(impute -> engineer -> select [-> scale] -> model). scikit-learn's search
objects clone that whole pipeline for every fold, so the imputer, the feature
engineer and the scaler are refitted on each fold's training rows only.

Folds come from ``TimeSeriesSplit``: each fold trains on readings that come
strictly before the readings it is scored on, mirroring how the model will be
used (learn from the past, predict the future). Only the training split is
passed in; validation and test are never seen during tuning.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, TimeSeriesSplit, cross_validate,
)
from sklearn.pipeline import Pipeline

from .config import ConfigError
from .models import build_estimator, build_model_pipeline

PARAM_PREFIX = "model__"


@dataclass
class TuningResult:
    """Outcome of tuning one model on one feature set."""

    name: str
    feature_set: str
    best_params: dict[str, Any]        # estimator parameter names (without the model__ prefix)
    best_pipeline: Pipeline            # best configuration refitted on the whole training split
    cv_results: pd.DataFrame           # one row per candidate configuration
    search_seconds: float


def make_time_series_cv(config: dict[str, Any]) -> TimeSeriesSplit:
    """``TimeSeriesSplit`` configured from ``tuning.cv``."""
    cv = config["tuning"]["cv"]
    return TimeSeriesSplit(n_splits=int(cv["n_splits"]), gap=int(cv.get("gap", 0)))


def check_chronological(timestamps: pd.Series) -> None:
    """Raise if the rows are not in time order (TimeSeriesSplit relies on row order)."""
    if not timestamps.is_monotonic_increasing:
        raise ValueError("Training rows must be sorted by time before TimeSeriesSplit is applied.")


def search_space(name: str, config: dict[str, Any]) -> dict[str, list]:
    """Search space for a model with the ``model__`` prefix, validated against the estimator."""
    try:
        params = config["tuning"]["search"][name]["params"]
    except KeyError as error:
        raise ConfigError(f"tuning.search.{name}.params is missing from the config.") from error
    valid = build_estimator(name, config).get_params()
    unknown = sorted(set(params) - set(valid))
    if unknown:
        raise ConfigError(f"{name} does not accept parameters {unknown}.")
    return {PARAM_PREFIX + key: list(values) for key, values in params.items()}


def _tidy_cv_results(search, name: str, feature_set: str) -> pd.DataFrame:
    """Readable table: one row per configuration with mean/SD of validation-fold and in-fold scores."""
    raw = pd.DataFrame(search.cv_results_)
    params = pd.json_normalize(raw["params"]).rename(columns=lambda c: c.removeprefix(PARAM_PREFIX))
    table = pd.concat([params, raw[[
        "mean_test_score", "std_test_score", "mean_train_score", "std_train_score",
        "rank_test_score", "mean_fit_time",
    ]]], axis=1)
    table.insert(0, "feature_set", feature_set)
    table.insert(0, "model", name)
    table["cv_gap"] = table["mean_train_score"] - table["mean_test_score"]   # in-fold minus held-out fold
    return table.sort_values("rank_test_score").reset_index(drop=True)


def tune_model(name: str, columns: Sequence[str], feature_set: str,
               X_train: pd.DataFrame, y_train: pd.Series,
               config: dict[str, Any]) -> TuningResult:
    """Search the configured space with chronological CV and refit the best configuration.

    The best configuration is the one with the highest mean cross-validated
    score (``tuning.scoring``). ``refit=True`` then fits it once on the whole
    training split, which is the model compared on validation afterwards.
    """
    settings = config["tuning"]["search"][name]
    pipeline = build_model_pipeline(name, list(columns), config)
    common = dict(scoring=config["tuning"]["scoring"], cv=make_time_series_cv(config),
                  refit=True, return_train_score=True, n_jobs=1, error_score="raise")
    if settings.get("method", "grid") == "grid":
        search = GridSearchCV(pipeline, search_space(name, config), **common)
    else:
        search = RandomizedSearchCV(pipeline, search_space(name, config), n_iter=int(settings["n_iter"]),
                                    random_state=config["random_state"], **common)
    start = time.perf_counter()
    search.fit(X_train, y_train)
    best = {key.removeprefix(PARAM_PREFIX): value for key, value in search.best_params_.items()}
    return TuningResult(name, feature_set, best, search.best_estimator_,
                        _tidy_cv_results(search, name, feature_set), time.perf_counter() - start)


def cross_validate_config(name: str, columns: Sequence[str], X_train: pd.DataFrame,
                          y_train: pd.Series, config: dict[str, Any],
                          params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Chronological CV score of one fixed configuration (e.g. the original, untuned one)."""
    result = cross_validate(build_model_pipeline(name, list(columns), config, params), X_train, y_train,
                            scoring=config["tuning"]["scoring"], cv=make_time_series_cv(config),
                            return_train_score=True, n_jobs=1)
    return {
        "cv_mean": float(np.mean(result["test_score"])), "cv_std": float(np.std(result["test_score"])),
        "cv_train_mean": float(np.mean(result["train_score"])), "cv_folds": result["test_score"].tolist(),
    }


__all__ = [
    "TuningResult", "check_chronological", "cross_validate_config", "make_time_series_cv",
    "search_space", "tune_model",
]
