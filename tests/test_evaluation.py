"""Tests for training the extra candidate feature sets (e.g. D)."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from src.modelling.config import ConfigError
from src.modelling.evaluation import candidate_feature_sets, train_candidate_feature_sets
from src.modelling.models import build_model_pipeline
from src.modelling.training import RESULT_COLUMNS

MODELS = ["logistic_regression", "random_forest", "hist_gradient_boosting"]
SET_D = ["temperature", "vibration_abs", "high_temperature", "high_vibration"]


@pytest.fixture(scope="module")
def small(datasets):
    return (datasets.X_train.iloc[:3000], datasets.y_train.iloc[:3000],
            datasets.X_val.iloc[:1000], datasets.y_val.iloc[:1000])


@pytest.fixture(scope="module")
def candidates(small, config):
    return train_candidate_feature_sets(*small, config)


def test_set_d_is_the_agreed_reduced_set(config):
    assert candidate_feature_sets(config) == {"D": SET_D}
    # The notebook-locked sets A/B/C are unchanged and D is not among them.
    assert set(config["feature_sets"]) == {"A", "B", "C"}


def test_candidate_sets_reject_leakage_and_label_clashes(config):
    leaky = copy.deepcopy(config)
    leaky["evaluation"]["candidate_feature_sets"] = {"E": ["temperature", "anomaly_flag"]}
    with pytest.raises(ConfigError, match="forbidden"):
        candidate_feature_sets(leaky)
    clash = copy.deepcopy(config)
    clash["evaluation"]["candidate_feature_sets"] = {"B": SET_D}
    with pytest.raises(ConfigError, match="clash"):
        candidate_feature_sets(clash)


def test_every_model_is_trained_on_set_d(candidates):
    results, trained = candidates
    assert set(trained) == {(m, "D") for m in MODELS}
    for model in trained.values():
        assert list(model.pipeline["model"].feature_names_in_) == SET_D
        assert [s for s, _ in model.pipeline.steps][-1] == "model"


def test_results_have_the_initial_experiment_format(candidates):
    results, _ = candidates
    assert list(results.columns) == RESULT_COLUMNS
    assert set(results["split"]) == {"train", "validation"}          # never the test split
    assert len(results) == len(MODELS) * 2
    assert (results["n_features"] == len(SET_D)).all()


def test_matches_building_the_pipeline_directly(candidates, small, config):
    """Same builder, same data -> identical predictions (nothing extra happens)."""
    X_tr, y_tr, X_va, _ = small
    _, trained = candidates
    direct = build_model_pipeline("hist_gradient_boosting", SET_D, config).fit(X_tr, y_tr)
    np.testing.assert_array_equal(trained[("hist_gradient_boosting", "D")].pipeline.predict_proba(X_va),
                                  direct.predict_proba(X_va))
