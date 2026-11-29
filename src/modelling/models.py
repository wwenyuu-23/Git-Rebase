"""Build model and baseline pipelines on top of the leakage-safe preprocessing.

Every pipeline has the same shape::

    impute -> engineer -> select [-> scale] -> model

so a single ``fit(X_train, y_train)`` fits the preprocessing and the estimator
on training data only. The final step is always named ``"model"``, so tuning
code can address parameters as ``model__<name>`` (e.g. ``model__C``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .baselines import ThresholdRuleClassifier
from .config import ConfigError, load_config
from .pipeline import build_preprocessing_pipeline

ESTIMATORS = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
}
DUMMY_BASELINES = ("dummy_prior", "dummy_stratified")
THRESHOLD_RULE = "threshold_rule"
BASELINES = (*DUMMY_BASELINES, THRESHOLD_RULE)

# The only columns the threshold rule reads (after imputation).
RULE_FEATURES = ("temperature", "vibration_abs")
# Dummy baselines ignore their inputs; they get feature set A only so that
# they run through the same preprocessing as every other pipeline.
DUMMY_FEATURE_SET = "A"


def is_baseline(name: str) -> bool:
    return name in BASELINES


def build_estimator(name: str, config: dict[str, Any] | None = None,
                    params: Mapping[str, Any] | None = None):
    """Create an unfitted estimator from config, optionally overriding parameters.

    ``params`` lets the tuning branch try other values without editing config.
    ``random_state`` is taken from the top-level config value when the
    estimator accepts one and it is not overridden.
    """
    config = config if config is not None else load_config()
    params = dict(params or {})

    if name in ESTIMATORS:
        if name not in config.get("models", {}):
            raise ConfigError(f"models.{name} is missing from the config.")
        estimator_cls = ESTIMATORS[name]
        merged = {**config["models"][name].get("params", {}), **params}
        if "random_state" in estimator_cls().get_params():
            merged.setdefault("random_state", config["random_state"])
        return estimator_cls(**merged)

    if name in DUMMY_BASELINES:
        settings = {**config["baselines"][name], **params}
        settings.setdefault("random_state", config["random_state"])
        return DummyClassifier(**settings)

    if name == THRESHOLD_RULE:
        return ThresholdRuleClassifier(
            temperature_threshold=config["thresholds"]["temperature"],
            vibration_threshold=config["thresholds"]["vibration"],
        )

    raise ConfigError(
        f"Unknown model {name!r}; choose from {sorted([*ESTIMATORS, *BASELINES])}."
    )


def build_model_pipeline(name: str, feature_set: str | Sequence[str] | None = None,
                         config: dict[str, Any] | None = None,
                         params: Mapping[str, Any] | None = None) -> Pipeline:
    """Build an unfitted ``Pipeline`` for a model or baseline.

    Parameters
    ----------
    name:
        ``logistic_regression``, ``random_forest``, ``hist_gradient_boosting``,
        ``dummy_prior``, ``dummy_stratified`` or ``threshold_rule``.
    feature_set:
        ``"A"``, ``"B"``, ``"C"`` or an explicit column list. Required for the
        three models. Must be omitted for ``threshold_rule`` (it always uses
        temperature and vibration_abs). Defaults to ``"A"`` for the dummies.
    params:
        Estimator parameter overrides (e.g. from tuning).
    """
    config = config if config is not None else load_config()

    if name == THRESHOLD_RULE:
        if feature_set is not None:
            raise ConfigError("threshold_rule uses fixed inputs; do not pass a feature_set.")
        feature_set = list(RULE_FEATURES)
    elif name in DUMMY_BASELINES:
        feature_set = feature_set if feature_set is not None else DUMMY_FEATURE_SET
    elif feature_set is None:
        raise ConfigError(f"{name} needs a feature_set (A, B, C or a column list).")

    steps = list(build_preprocessing_pipeline(feature_set, config).steps)
    if name in ESTIMATORS and config["models"][name].get("scale", False):
        steps.append(("scale", StandardScaler().set_output(transform="pandas")))
    steps.append(("model", build_estimator(name, config, params)))
    return Pipeline(steps)


def is_probabilistic(pipeline: Pipeline) -> bool:
    """True if the pipeline can output class probabilities (the threshold rule cannot)."""
    return hasattr(pipeline, "predict_proba")
