"""Permutation feature importance for the fitted model pipelines.

Two levels are measured, because the engineered features are created INSIDE
each pipeline (impute -> engineer -> select [-> scale] -> model):

* ``raw_input``   - shuffle a column of the original model inputs (``X_val``)
  and score the WHOLE pipeline. Shuffling ``temperature`` also changes the
  engineered features rebuilt from it, so this measures how much the model
  relies on a raw sensor including everything derived from it.
* ``model_input`` - run the fitted preprocessing once, then shuffle one column
  of the matrix the classifier actually receives (the 5/7/6 columns of
  feature set A/B/C, already scaled for Logistic Regression) and score the
  fitted ``"model"`` step. This measures reliance on each individual
  engineered feature.

Nothing here fits a model: every function takes an already-fitted pipeline
and the data it should be scored on. Callers pass the validation split; the
test split is never needed.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import get_scorer
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from .models import BASELINES

LEVEL_RAW = "raw_input"
LEVEL_MODEL = "model_input"
MODEL_STEP = "model"

SUMMARY_COLUMNS = [
    "model", "feature_set", "level", "feature", "rank", "baseline_score",
    "importance_mean", "importance_std", "importance_min", "importance_max",
    "n_repeats", "reliably_positive",
]
REPEAT_COLUMNS = ["model", "feature_set", "level", "feature", "repeat", "importance"]


@dataclass
class ImportanceResult:
    """Permutation importance of one fitted pipeline at one level."""

    summary: pd.DataFrame   # one row per feature
    repeats: pd.DataFrame   # one row per feature x repeat
    baseline_score: float   # score with nothing shuffled


def split_fitted_pipeline(pipeline: Pipeline) -> tuple[Pipeline, Any]:
    """Return ``(preprocessing, classifier)`` of a fitted pipeline.

    The preprocessing part is every step before ``"model"`` and is already
    fitted; it is a view of the same objects, so nothing is refitted.
    """
    if not isinstance(pipeline, Pipeline) or pipeline.steps[-1][0] != MODEL_STEP:
        raise ValueError(f"Expected a Pipeline whose last step is named {MODEL_STEP!r}.")
    classifier = pipeline.named_steps[MODEL_STEP]
    check_is_fitted(classifier)
    return pipeline[:-1], classifier


def model_input_frame(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Transform ``X`` with the fitted preprocessing: exactly what the classifier receives.

    Raises if the column names or their order differ from what the classifier
    was fitted on, so importance can never be attached to the wrong feature.
    """
    preprocessing, classifier = split_fitted_pipeline(pipeline)
    transformed = preprocessing.transform(X)
    if not isinstance(transformed, pd.DataFrame):
        raise TypeError("The preprocessing steps must return a pandas DataFrame.")
    expected = list(getattr(classifier, "feature_names_in_", []))
    if list(transformed.columns) != expected:
        raise ValueError(
            f"Transformed columns {list(transformed.columns)} do not match the classifier's "
            f"fitted feature order {expected}."
        )
    return transformed


def _permutation(estimator, X: pd.DataFrame, y: pd.Series, scoring: str,
                 n_repeats: int, random_state: int) -> ImportanceResult:
    """Run scikit-learn's permutation importance and return tidy tables."""
    baseline = float(get_scorer(scoring)(estimator, X, y))
    result = permutation_importance(estimator, X, y, scoring=scoring,
                                    n_repeats=n_repeats, random_state=random_state)
    features = list(X.columns)

    summary = pd.DataFrame({
        "feature": features,
        "baseline_score": baseline,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
        "importance_min": result.importances.min(axis=1),
        "importance_max": result.importances.max(axis=1),
        "n_repeats": n_repeats,
    })
    # A drop is called "reliably positive" when it stays above zero by more than
    # two standard deviations of the repeat-to-repeat variation.
    summary["reliably_positive"] = (summary["importance_mean"] - 2 * summary["importance_std"]) > 0
    summary["rank"] = summary["importance_mean"].rank(ascending=False, method="min").astype(int)

    repeats = pd.DataFrame(result.importances, index=features).rename_axis("feature")
    repeats = repeats.reset_index().melt(id_vars="feature", var_name="repeat", value_name="importance")
    return ImportanceResult(summary, repeats, baseline)


def raw_input_importance(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, *,
                         scoring: str = "average_precision", n_repeats: int = 20,
                         random_state: int = 42) -> ImportanceResult:
    """Shuffle each original input column and score the complete pipeline."""
    split_fitted_pipeline(pipeline)          # validates the pipeline shape and fit state
    return _permutation(pipeline, X, y, scoring, n_repeats, random_state)


def model_input_importance(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, *,
                           scoring: str = "average_precision", n_repeats: int = 20,
                           random_state: int = 42) -> ImportanceResult:
    """Shuffle each column the classifier receives (after impute/engineer/select/scale)."""
    transformed = model_input_frame(pipeline, X)
    _, classifier = split_fitted_pipeline(pipeline)
    return _permutation(classifier, transformed, y, scoring, n_repeats, random_state)


LEVEL_FUNCTIONS = {LEVEL_RAW: raw_input_importance, LEVEL_MODEL: model_input_importance}


def run_permutation_importance(trained: dict, X: pd.DataFrame, y: pd.Series,
                               config: dict[str, Any],
                               keys: Iterable[tuple[str, str]] | None = None,
                               levels: Iterable[str] = (LEVEL_RAW, LEVEL_MODEL),
                               verbose: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Permutation importance for several fitted pipelines.

    Parameters
    ----------
    trained:
        The dict returned by ``run_initial_experiments`` (key -> ``TrainedModel``).
    X, y:
        The data to score on - the validation split.
    keys:
        ``(model, feature_set)`` keys to analyse. Defaults to every non-baseline key.
    levels:
        ``raw_input`` and/or ``model_input``.

    Returns
    -------
    summary, repeats:
        Tidy tables with the columns ``SUMMARY_COLUMNS`` and ``REPEAT_COLUMNS``.
    """
    settings = config["importance"]
    keys = list(keys) if keys is not None else [k for k in trained if k[0] not in BASELINES]
    summaries, repeats = [], []
    for model_name, feature_set in keys:
        pipeline = trained[(model_name, feature_set)].pipeline
        for level in levels:
            result = LEVEL_FUNCTIONS[level](
                pipeline, X, y, scoring=settings["scoring"], n_repeats=settings["n_repeats"],
                random_state=config["random_state"],
            )
            labels = {"model": model_name, "feature_set": feature_set, "level": level}
            summaries.append(result.summary.assign(**labels))
            repeats.append(result.repeats.assign(**labels))
            if verbose:
                print(f"  {model_name:<24} set {feature_set}  {level:<12} "
                      f"baseline {settings['scoring']} = {result.baseline_score:.4f}")
    summary = pd.concat(summaries, ignore_index=True)[SUMMARY_COLUMNS]
    return summary, pd.concat(repeats, ignore_index=True)[REPEAT_COLUMNS]


__all__ = [
    "ImportanceResult", "LEVEL_MODEL", "LEVEL_RAW", "REPEAT_COLUMNS", "SUMMARY_COLUMNS",
    "model_input_frame", "model_input_importance", "raw_input_importance",
    "run_permutation_importance", "split_fitted_pipeline",
]
