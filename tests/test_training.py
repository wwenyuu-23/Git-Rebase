"""Tests for the experiment runner (on small chronological slices for speed)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.modelling.training import RESULT_COLUMNS, experiment_plan, run_initial_experiments


@pytest.fixture(scope="module")
def run(datasets, config):
    X_tr, y_tr = datasets.X_train.iloc[:3000], datasets.y_train.iloc[:3000]
    X_va, y_va = datasets.X_val.iloc[:1000], datasets.y_val.iloc[:1000]
    results, trained = run_initial_experiments(X_tr, y_tr, X_va, y_va, config)
    return results, trained, (X_tr, y_tr, X_va, y_va)


def test_plan_has_three_baselines_and_nine_model_runs(config):
    plan = experiment_plan(config)
    assert plan[:3] == [("dummy_prior", "none"), ("dummy_stratified", "none"), ("threshold_rule", "rule")]
    models = [p for p in plan[3:]]
    assert len(models) == 9
    assert {m for m, _ in models} == {"logistic_regression", "random_forest", "hist_gradient_boosting"}
    assert {fs for _, fs in models} == {"A", "B", "C"}


def test_results_cover_every_run_on_train_and_validation_only(run):
    results, trained, _ = run
    assert list(results.columns) == RESULT_COLUMNS
    assert len(results) == 12 * 2 and len(trained) == 12
    assert set(results["split"]) == {"train", "validation"}            # never "test"


def test_row_counts_match_the_data_given(run):
    results, _, (X_tr, y_tr, X_va, y_va) = run
    train_rows, val_rows = results[results.split == "train"], results[results.split == "validation"]
    assert (train_rows.n_rows == len(X_tr)).all() and (train_rows.positives == y_tr.sum()).all()
    assert (val_rows.n_rows == len(X_va)).all() and (val_rows.positives == y_va.sum()).all()
    cm_total = results[["tn", "fp", "fn", "tp"]].sum(axis=1)
    assert (cm_total == results.n_rows).all()


def test_probability_rows_use_default_threshold_and_rule_has_no_scores(run, config):
    results, _, _ = run
    prob = results[results.score_type == "probability"]
    rule = results[results.model == "threshold_rule"]
    assert (prob.threshold == config["experiment"]["default_threshold"]).all()
    assert prob[["pr_auc", "roc_auc"]].notna().all().all()
    assert (rule.score_type == "operating_point").all()
    assert rule[["threshold", "pr_auc", "roc_auc"]].isna().all().all()


def test_number_of_features_matches_feature_set(run, config):
    results, _, _ = run
    for fs, cols in config["feature_sets"].items():
        assert (results.loc[results.feature_set == fs, "n_features"] == len(cols)).all()
    assert (results.loc[results.model == "threshold_rule", "n_features"] == 2).all()


def test_preprocessing_fitted_on_the_training_data_only(run):
    _, trained, (X_tr, _, _, _) = run
    expected = X_tr.groupby("machine_id")["temperature"].median()
    for model in trained.values():
        pd.testing.assert_series_equal(
            model.pipeline["impute"].group_medians_["temperature"], expected, check_names=False
        )


def test_fit_times_are_recorded(run):
    results, trained, _ = run
    assert all(m.fit_seconds > 0 for m in trained.values())
    assert results["fit_seconds"].gt(0).all()


def test_trained_pipelines_are_reusable(run):
    _, trained, (_, _, X_va, _) = run
    model = trained[("hist_gradient_boosting", "B")]
    proba = model.pipeline.predict_proba(X_va)[:, 1]
    assert proba.shape == (len(X_va),) and not np.isnan(proba).any()
    assert not math.isnan(model.fit_seconds)
