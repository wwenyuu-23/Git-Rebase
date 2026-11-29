"""End-to-end tests for the preprocessing pipeline on the real data.

Covers: agreement with the existing feature-engineered CSV, feature sets
identical to the notebook, exclusion of leakage columns, and proof that the
validation and test splits cannot influence the fitted preprocessing.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

from src.modelling.config import REPO_ROOT, ConfigError
from src.modelling.data import prepare_datasets
from src.modelling.pipeline import build_preprocessing_pipeline, resolve_feature_columns

FE_NOTEBOOK = REPO_ROOT / "02_feature_engineering.ipynb"
ENGINEERED = ["high_temperature", "temperature_excess", "high_vibration",
              "vibration_excess", "combined_sensor_risk"]
FLAGS = ["high_temperature", "high_vibration", "combined_sensor_risk"]


def _fit_on_train(datasets, feature_set, config):
    return build_preprocessing_pipeline(feature_set, config).fit(datasets.X_train)


def _engineered_output(pipeline, X):
    """Output of the impute + engineer steps (before feature-set selection)."""
    return pipeline[:-1].transform(X)


# --- 7. Pipeline features match the existing feature-engineered CSV ---------------

def test_engineered_features_match_existing_csv_for_every_row(datasets, fe_frame, config):
    pipeline = _fit_on_train(datasets, "B", config)
    for X in (datasets.X_train, datasets.X_val, datasets.X_test):
        out = _engineered_output(pipeline, X)
        stored = fe_frame.loc[X.index]
        for col in FLAGS:
            assert (out[col].to_numpy() == stored[col].to_numpy()).all(), col
        for col in ("temperature_excess", "vibration_excess"):
            np.testing.assert_allclose(out[col], stored[col], err_msg=col)


def test_observed_temperatures_unchanged_and_imputed_ones_close(datasets, fe_frame, config):
    """Observed readings are untouched; re-imputed ones differ only by the
    small train-only vs full-data median difference (at most 0.45 C here)."""
    pipeline = _fit_on_train(datasets, "A", config)
    for X in (datasets.X_train, datasets.X_val, datasets.X_test):
        out = _engineered_output(pipeline, X)
        stored = fe_frame.loc[X.index, "temperature"]
        observed = X["temperature_missing"].eq(0).to_numpy()
        np.testing.assert_array_equal(out["temperature"].to_numpy()[observed], stored.to_numpy()[observed])
        assert np.abs(out["temperature"].to_numpy()[~observed] - stored.to_numpy()[~observed]).max() < 0.5


def test_feature_sets_are_identical_to_the_notebook(config):
    """Read FEATURE_SETS straight from 02_feature_engineering.ipynb and compare."""
    notebook = json.loads(FE_NOTEBOOK.read_text(encoding="utf-8"))
    cell = next("".join(c["source"]) for c in notebook["cells"]
                if c["cell_type"] == "code" and "FEATURE_SETS = {" in "".join(c["source"]))
    namespace: dict = {}
    exec(cell.split("EXCLUDED")[0], namespace)      # only the dict literal
    notebook_sets = {name: spec["columns"] for name, spec in namespace["FEATURE_SETS"].items()}
    assert config["feature_sets"] == notebook_sets


@pytest.mark.parametrize("feature_set, n_columns", [("A", 5), ("B", 7), ("C", 6)])
def test_pipeline_output_has_feature_set_columns_in_order(datasets, config, feature_set, n_columns):
    pipeline = _fit_on_train(datasets, feature_set, config)
    out = pipeline.transform(datasets.X_val)
    assert list(out.columns) == config["feature_sets"][feature_set]
    assert out.shape == (len(datasets.X_val), n_columns)
    assert out.notna().all().all()
    assert list(pipeline.get_feature_names_out()) == config["feature_sets"][feature_set]


# --- 8. Target, identifier and leakage columns never reach the model ---------------

@pytest.mark.parametrize("feature_set", ["A", "B", "C"])
def test_pipeline_output_excludes_forbidden_columns(datasets, config, feature_set):
    cols = config["columns"]
    forbidden = set(cols["leakage"]) | {cols["target"], cols["timestamp"], cols["split"], cols["group"]}
    out = _fit_on_train(datasets, feature_set, config).transform(datasets.X_test)
    assert not forbidden & set(out.columns)


@pytest.mark.parametrize("bad_column", ["maintenance_required", "failure_type", "anomaly_flag",
                                        "downtime_risk", "machine_status",
                                        "predicted_remaining_life", "machine_id", "timestamp"])
def test_explicit_feature_list_rejects_forbidden_columns(config, bad_column):
    with pytest.raises(ConfigError, match="forbidden"):
        resolve_feature_columns(["temperature", bad_column], config)


def test_unknown_feature_set_is_rejected(config):
    with pytest.raises(ConfigError, match="Unknown feature set"):
        build_preprocessing_pipeline("Z", config)


def test_ablation_list_can_add_temperature_missing(datasets, config):
    columns = config["feature_sets"]["B"] + ["temperature_missing"]
    out = build_preprocessing_pipeline(columns, config).fit(datasets.X_train).transform(datasets.X_val)
    assert list(out.columns) == columns


# --- 9. Validation and test data do not influence the fitted preprocessing ---------

def test_corrupting_validation_and_test_does_not_change_fitted_state(
        datasets, fe_frame, config, tmp_path):
    """Rewrite the CSV with absurd validation/test temperatures and extra
    missing values, rerun the whole preparation + fit, and check that the
    fitted medians and the training output are exactly the same."""
    corrupted = fe_frame.copy()
    later = corrupted["data_split"].isin(["validation", "test"])
    corrupted.loc[later, "temperature"] = 999.0
    corrupted.loc[later, "temperature_missing"] = 1 - corrupted.loc[later, "temperature_missing"]
    corrupted_csv = tmp_path / "corrupted.csv"
    corrupted.to_csv(corrupted_csv, index=False)

    corrupted_config = copy.deepcopy(config)
    corrupted_config["paths"]["feature_engineered_csv"] = corrupted_csv
    corrupted_data = prepare_datasets(corrupted_config)

    original = _fit_on_train(datasets, "B", config)
    rerun = _fit_on_train(corrupted_data, "B", corrupted_config)

    pd.testing.assert_frame_equal(original["impute"].group_medians_, rerun["impute"].group_medians_)
    pd.testing.assert_series_equal(original["impute"].global_medians_, rerun["impute"].global_medians_)
    pd.testing.assert_frame_equal(original.transform(datasets.X_train),
                                  rerun.transform(corrupted_data.X_train))


def test_sanity_fitting_on_all_rows_would_change_the_medians(datasets, config):
    """Guards the previous test: including later splits in fit DOES change the
    medians, so equality above genuinely shows they were excluded."""
    X_all = pd.concat([datasets.X_train, datasets.X_val, datasets.X_test])
    train_only = _fit_on_train(datasets, "B", config)["impute"].group_medians_
    all_rows = build_preprocessing_pipeline("B", config).fit(X_all)["impute"].group_medians_
    assert not train_only.equals(all_rows)


def test_transforming_later_splits_does_not_change_fitted_state(datasets, config):
    pipeline = _fit_on_train(datasets, "B", config)
    medians_before = pipeline["impute"].group_medians_.copy()
    pipeline.transform(datasets.X_val)
    pipeline.transform(datasets.X_test)
    pd.testing.assert_frame_equal(pipeline["impute"].group_medians_, medians_before)


def test_each_row_is_transformed_independently_of_other_rows(datasets, config):
    """A validation row's output depends only on that row and the train-fitted state."""
    pipeline = _fit_on_train(datasets, "B", config)
    full = pipeline.transform(datasets.X_val)
    sample = datasets.X_val.sample(200, random_state=config["random_state"])
    pd.testing.assert_frame_equal(pipeline.transform(sample), full.loc[sample.index])
