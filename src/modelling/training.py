"""Train models and baselines and record training/validation metrics.

The functions here take the training and validation sets explicitly and never
receive the test set, so the initial experiments cannot touch it.

No hyperparameter tuning, model selection or decision-threshold choice happens
here. Threshold-based metrics for probabilistic models use the fixed
``experiment.default_threshold`` (0.5) from config, which is only a provisional
cut-off.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from .config import load_config
from .metrics import evaluate_model
from .models import BASELINES, DUMMY_BASELINES, THRESHOLD_RULE, build_model_pipeline

# Labels used in the feature_set column for baselines that don't use A/B/C.
DUMMY_FEATURE_LABEL = "none"
RULE_FEATURE_LABEL = "rule"

RESULT_COLUMNS = [
    "model", "model_type", "feature_set", "split", "score_type", "threshold",
    "pr_auc", "roc_auc", "precision", "recall", "f1",
    "tn", "fp", "fn", "tp", "alert_rate", "n_rows", "positives",
    "n_features", "fit_seconds",
]


@dataclass
class TrainedModel:
    """A pipeline fitted on the training split, with its fit time."""

    name: str
    feature_set: str
    pipeline: Pipeline
    fit_seconds: float

    @property
    def key(self) -> tuple[str, str]:
        return self.name, self.feature_set


def experiment_plan(config: dict[str, Any]) -> list[tuple[str, str]]:
    """(model name, feature-set label) pairs: baselines first, then models x sets."""
    experiment = config["experiment"]
    plan = []
    for name in experiment["baselines"]:
        if name not in BASELINES:
            raise ValueError(f"Unknown baseline in experiment.baselines: {name!r}")
        plan.append((name, RULE_FEATURE_LABEL if name == THRESHOLD_RULE else DUMMY_FEATURE_LABEL))
    for name in experiment["models"]:
        for feature_set in experiment["feature_sets"]:
            plan.append((name, feature_set))
    return plan


def train_model(name: str, feature_set: str, X_train: pd.DataFrame, y_train: pd.Series,
                config: dict[str, Any], params: dict[str, Any] | None = None) -> TrainedModel:
    """Build and fit one pipeline on the training data only."""
    pipeline_feature_set = None if feature_set in (DUMMY_FEATURE_LABEL, RULE_FEATURE_LABEL) else feature_set
    pipeline = build_model_pipeline(name, pipeline_feature_set, config, params)
    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    return TrainedModel(name, feature_set, pipeline, time.perf_counter() - start)


def evaluate_trained(trained: TrainedModel, datasets: dict[str, tuple[pd.DataFrame, pd.Series]],
                     threshold: float) -> list[dict[str, Any]]:
    """One result row per (split name -> (X, y)) for a fitted model."""
    rows = []
    for split, (X, y) in datasets.items():
        metrics = evaluate_model(trained.pipeline, X, y, threshold)
        rows.append({
            "model": trained.name,
            "model_type": "baseline" if trained.name in BASELINES else "model",
            "feature_set": trained.feature_set,
            "split": split,
            "n_features": int(trained.pipeline["model"].n_features_in_),
            "fit_seconds": trained.fit_seconds,
            **metrics,
        })
    return rows


def run_initial_experiments(X_train: pd.DataFrame, y_train: pd.Series,
                            X_val: pd.DataFrame, y_val: pd.Series,
                            config: dict[str, Any] | None = None,
                            verbose: bool = False) -> tuple[pd.DataFrame, dict[tuple[str, str], TrainedModel]]:
    """Fit every planned pipeline on train and evaluate it on train and validation.

    Returns
    -------
    results:
        One row per (model, feature set, split) with the columns in
        ``RESULT_COLUMNS``.
    trained:
        Fitted pipelines keyed by ``(model name, feature-set label)``, ready
        for reuse by the evaluation branch (e.g. permutation importance).
    """
    config = config if config is not None else load_config()
    threshold = config["experiment"]["default_threshold"]
    splits = {"train": (X_train, y_train), "validation": (X_val, y_val)}

    rows, trained = [], {}
    for name, feature_set in experiment_plan(config):
        model = train_model(name, feature_set, X_train, y_train, config)
        trained[model.key] = model
        rows.extend(evaluate_trained(model, splits, threshold))
        if verbose:
            print(f"  trained {name:<24} set {feature_set:<5} in {model.fit_seconds:6.2f} s")

    return pd.DataFrame(rows, columns=RESULT_COLUMNS), trained


__all__ = [
    "DUMMY_BASELINES", "RESULT_COLUMNS", "TrainedModel", "evaluate_trained",
    "experiment_plan", "run_initial_experiments", "train_model",
]
