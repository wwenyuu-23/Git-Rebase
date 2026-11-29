"""Assemble the leakage-safe preprocessing pipeline for a feature set.

Pipeline steps (each fitted on whatever is passed to ``fit`` - the training
split only)::

    GroupMedianImputer        per-machine temperature medians learned from train;
                              drops machine_id
    ThresholdFeatureEngineer  rebuilds the five engineered features (stateless)
    ColumnSelector            keeps the columns of feature set A, B or C

Model-specific steps (e.g. scaling for Logistic Regression) and the estimator
are appended later by the model-training code.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sklearn.pipeline import Pipeline

from .config import ConfigError, load_config
from .transformers import ColumnSelector, GroupMedianImputer, ThresholdFeatureEngineer


def resolve_feature_columns(feature_set: str | Sequence[str], config: dict[str, Any]) -> list[str]:
    """Return the columns for a named feature set ("A", "B", "C") or an explicit list.

    An explicit list allows later ablations (e.g. set B plus temperature_missing).
    Target, timestamp, split, identifier and leakage columns are always rejected.
    """
    if isinstance(feature_set, str):
        if feature_set not in config["feature_sets"]:
            raise ConfigError(
                f"Unknown feature set {feature_set!r}; "
                f"choose from {sorted(config['feature_sets'])}."
            )
        columns = list(config["feature_sets"][feature_set])
    else:
        columns = list(feature_set)
        if not columns:
            raise ConfigError("An explicit feature list must not be empty.")

    cols = config["columns"]
    forbidden = set(cols["leakage"]) | {cols["target"], cols["timestamp"], cols["split"], cols["group"]}
    leaked = forbidden & set(columns)
    if leaked:
        raise ConfigError(f"Feature list contains forbidden columns: {sorted(leaked)}")
    return columns


def build_preprocessing_pipeline(feature_set: str | Sequence[str],
                                 config: dict[str, Any] | None = None) -> Pipeline:
    """Build the (unfitted) preprocessing pipeline for one feature set."""
    config = config if config is not None else load_config()
    cols, thresholds = config["columns"], config["thresholds"]

    return Pipeline([
        ("impute", GroupMedianImputer(group_col=cols["group"], columns=(cols["imputed"],))),
        ("engineer", ThresholdFeatureEngineer(
            temperature_threshold=thresholds["temperature"],
            vibration_threshold=thresholds["vibration"],
        )),
        ("select", ColumnSelector(columns=tuple(resolve_feature_columns(feature_set, config)))),
    ])
