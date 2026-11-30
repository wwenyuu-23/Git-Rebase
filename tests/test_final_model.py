"""Tests for the frozen final model helpers (no test-split data is used)."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import sklearn

from src.modelling.config import REPO_ROOT, ConfigError
from src.modelling.final_model import (
    build_final_pipeline, final_settings, load_final_model, predict_alerts, save_final_model,
)

SET_D = ["temperature", "vibration_abs", "high_temperature", "high_vibration"]


@pytest.fixture(scope="module")
def fitted(datasets, config):
    return build_final_pipeline(config).fit(datasets.X_train.iloc[:4000], datasets.y_train.iloc[:4000])


def test_frozen_settings(config):
    settings = final_settings(config)
    assert settings["model"] == "hist_gradient_boosting" and settings["feature_set"] == "D"
    assert settings["columns"] == SET_D
    assert settings["decision_threshold"] == pytest.approx(0.7463)
    tuned = json.loads((REPO_ROOT / "docs/results/tuning_environment.json")
                       .read_text(encoding="utf-8"))["best_params"]["hist_gradient_boosting"]
    assert settings["params"] == tuned                                   # frozen = Stage 3 tuned settings


def test_invalid_threshold_is_rejected(config):
    bad = copy.deepcopy(config)
    bad["final_model"]["decision_threshold"] = 1.5
    with pytest.raises(ConfigError, match="between 0 and 1"):
        final_settings(bad)


def test_final_pipeline_contains_all_preprocessing(fitted):
    assert [name for name, _ in fitted.steps] == ["impute", "engineer", "select", "model"]
    model = fitted.named_steps["model"]
    assert list(model.feature_names_in_) == SET_D
    assert model.learning_rate == 0.05 and model.max_leaf_nodes == 15 and model.class_weight == "balanced"


def test_predict_alerts_applies_threshold(fitted, datasets):
    X = datasets.X_val.iloc[:500]
    out = predict_alerts(fitted, X, 0.7463)
    assert list(out.columns) == ["maintenance_probability", "maintenance_alert"]
    expected = (fitted.predict_proba(X)[:, 1] >= 0.7463).astype(int)
    np.testing.assert_array_equal(out["maintenance_alert"].to_numpy(), expected)


def test_save_and_load_round_trip(fitted, config, datasets, tmp_path):
    model_path, meta_path = tmp_path / "m.joblib", tmp_path / "m.json"
    meta = save_final_model(fitted, config, {"note": "unit test"}, model_path, meta_path)
    assert meta["scikit_learn_version"] == sklearn.__version__ and meta["note"] == "unit test"
    loaded, loaded_meta = load_final_model(model_path, meta_path)
    X = datasets.X_val.iloc[:300]
    np.testing.assert_array_equal(loaded.predict_proba(X), fitted.predict_proba(X))
    assert loaded_meta["required_input_columns"] == config["columns"]["model_inputs"]


def test_load_refuses_other_sklearn_version(fitted, config, tmp_path):
    model_path, meta_path = tmp_path / "m.joblib", tmp_path / "m.json"
    save_final_model(fitted, config, None, model_path, meta_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["scikit_learn_version"] = "0.0.0"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(RuntimeError, match="scikit-learn"):
        load_final_model(model_path, meta_path)
