"""Train the extra candidate feature sets used in the evaluation stage.

The initial experiment (``training.run_initial_experiments``) covers feature
sets A, B and C, which must stay identical to the feature engineering notebook.
Feature sets added later by group decision (e.g. D) live under
``evaluation.candidate_feature_sets`` in the config and are trained here with
the SAME builders and metrics as the initial experiment:

    build_model_pipeline(model, <column list>)  ->  fit on train  ->  evaluate_trained

Results and fitted pipelines have exactly the same format as
``run_initial_experiments``, so the two can be combined. The test split is
never passed to these functions.
"""

from __future__ import annotations

import time
from typing import Any

import pandas as pd

from .config import ConfigError, load_config
from .models import build_model_pipeline
from .pipeline import resolve_feature_columns
from .training import RESULT_COLUMNS, TrainedModel, evaluate_trained


def candidate_feature_sets(config: dict[str, Any]) -> dict[str, list[str]]:
    """Return ``{label: columns}`` for the extra feature sets, validated against leakage."""
    sets = config.get("evaluation", {}).get("candidate_feature_sets", {}) or {}
    clashes = set(sets) & set(config["feature_sets"])
    if clashes:
        raise ConfigError(f"Candidate feature set labels clash with feature_sets: {sorted(clashes)}")
    # resolve_feature_columns rejects target, timestamp, split, identifier and leakage columns.
    return {label: resolve_feature_columns(list(columns), config) for label, columns in sets.items()}


def train_candidate_feature_sets(X_train: pd.DataFrame, y_train: pd.Series,
                                 X_val: pd.DataFrame, y_val: pd.Series,
                                 config: dict[str, Any] | None = None,
                                 verbose: bool = False
                                 ) -> tuple[pd.DataFrame, dict[tuple[str, str], TrainedModel]]:
    """Fit every model on every candidate feature set (training split only).

    Returns the same ``(results, trained)`` pair as ``run_initial_experiments``:
    results rows for train and validation, and fitted pipelines keyed by
    ``(model name, feature-set label)``.
    """
    config = config if config is not None else load_config()
    threshold = config["experiment"]["default_threshold"]
    splits = {"train": (X_train, y_train), "validation": (X_val, y_val)}

    rows, trained = [], {}
    for label, columns in candidate_feature_sets(config).items():
        for name in config["experiment"]["models"]:
            pipeline = build_model_pipeline(name, columns, config)
            start = time.perf_counter()
            pipeline.fit(X_train, y_train)
            model = TrainedModel(name, label, pipeline, time.perf_counter() - start)
            trained[model.key] = model
            rows.extend(evaluate_trained(model, splits, threshold))
            if verbose:
                print(f"  trained {name:<24} set {label:<5} in {model.fit_seconds:6.2f} s")
    return pd.DataFrame(rows, columns=RESULT_COLUMNS), trained


__all__ = ["candidate_feature_sets", "train_candidate_feature_sets"]
