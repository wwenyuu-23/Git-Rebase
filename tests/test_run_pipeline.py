"""Tests for the end-to-end pipeline, run on a small synthetic dataset in a temporary folder."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.pipeline import Pipeline

from src import run_pipeline as rp
from src.modelling.config import REPO_ROOT, ConfigError, load_config
from src.modelling.data import DataValidationError
from src.modelling.final_model import load_final_model

N_ROWS = 2000
N_TRAIN, N_VAL = 1400, 300
OUTPUTS = {"final_model.joblib", "validation_predictions.csv", "run_metadata.json"}
HISTORICAL_DIRS = ("docs", "saved_model")


def make_raw() -> pd.DataFrame:
    """Synthetic readings in the raw CSV format (day-first timestamps, missing temperatures)."""
    rng = np.random.default_rng(0)
    temperature, vibration = rng.normal(75, 10, N_ROWS), rng.normal(50, 18, N_ROWS)
    target = (temperature > 90) | (np.abs(vibration) > 80) | (rng.random(N_ROWS) < 0.1)
    temperature[rng.random(N_ROWS) < 0.1] = np.nan
    times = pd.date_range("2025-01-01", periods=N_ROWS, freq="40min")        # reaches day 13+
    return pd.DataFrame({
        "timestamp": times.strftime("%d/%m/%Y %H:%M"),
        "machine_id": rng.integers(1, 6, N_ROWS),
        "temperature": temperature,
        "vibration": vibration,
        "humidity": rng.uniform(30, 80, N_ROWS),
        "pressure": rng.uniform(1, 5, N_ROWS),
        "energy_consumption": rng.uniform(0.5, 5, N_ROWS),
        "machine_status": 1,
        "anomaly_flag": 0,
        "predicted_remaining_life": 100,
        "failure_type": "Normal",
        "downtime_risk": 0.0,
        "maintenance_required": target.astype(int),
    })


class Project:
    """A temporary raw CSV, config and output folder."""

    def __init__(self, folder: Path, config: dict):
        self.folder, self.out = folder, folder / "outputs"
        self.raw_csv, self.config_path = folder / "raw.csv", folder / "config.yaml"
        self.config = copy.deepcopy(config)
        self.config["paths"] = {
            "raw_csv": str(self.raw_csv),
            "cleaned_csv": str(folder / "cleaned.csv"),
            "feature_engineered_csv": str(folder / "featured.csv"),
        }
        self.write(make_raw())

    def write(self, raw: pd.DataFrame | None = None) -> None:
        if raw is not None:
            raw.to_csv(self.raw_csv, index=False)
        self.config_path.write_text(yaml.safe_dump(self.config), encoding="utf-8")

    def run(self) -> dict:
        return rp.run_pipeline(self.config_path, self.out)

    def fails(self, cause: type[Exception], match: str) -> None:
        """The run must fail with this cause and leave no outputs behind."""
        with pytest.raises(rp.PipelineError, match=match) as caught:
            self.run()
        assert isinstance(caught.value.__cause__, cause)
        assert not self.out.exists()


@pytest.fixture
def project(tmp_path, config):
    return Project(tmp_path, config)


@pytest.fixture(scope="module")
def finished(tmp_path_factory, config):
    """One successful run shared by the read-only tests."""
    project = Project(tmp_path_factory.mktemp("pipeline"), config)
    project.metadata = project.run()
    return project


def snapshot() -> dict[str, str]:
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for name in HISTORICAL_DIRS for path in (REPO_ROOT / name).rglob("*") if path.is_file()}


# --- Successful run ----------------------------------------------------------------

def test_run_writes_exactly_the_expected_files(finished):
    assert {path.name for path in finished.out.iterdir()} == OUTPUTS
    assert {path.name for path in finished.folder.iterdir()} == {
        "raw.csv", "config.yaml", "cleaned.csv", "featured.csv", "data_cleaning_output.txt", "outputs"}


def test_model_uses_the_frozen_settings(finished):
    model = joblib.load(finished.out / rp.MODEL_FILE).named_steps["model"]
    assert type(model).__name__ == "HistGradientBoostingClassifier"
    expected = {"learning_rate": 0.05, "max_iter": 100, "max_leaf_nodes": 15, "min_samples_leaf": 100,
                "class_weight": "balanced", "early_stopping": False, "random_state": 42}
    assert {key: model.get_params()[key] for key in expected} == expected
    assert list(model.feature_names_in_) == [
        "temperature", "vibration_abs", "high_temperature", "high_vibration"]


def test_saved_model_loads_and_reproduces_the_predictions(finished):
    pipeline, metadata = load_final_model(finished.out / rp.MODEL_FILE, finished.out / rp.METADATA_FILE)
    X_val = rp.load_training_data(load_config(finished.config_path))["validation"][metadata["required_input_columns"]]
    saved = pd.read_csv(finished.out / rp.PREDICTIONS_FILE)
    np.testing.assert_allclose(pipeline.predict_proba(X_val)[:, 1], saved["maintenance_probability"])


def test_saved_model_loads_without_pyarrow(finished):
    """requirements.txt has no pyarrow, so the model must not depend on it."""
    path = finished.out / rp.MODEL_FILE
    assert b"pyarrow" not in path.read_bytes()
    code = "import sys; sys.modules['pyarrow'] = None; import joblib; joblib.load(sys.argv[1])"
    subprocess.run([sys.executable, "-c", code, str(path)], cwd=REPO_ROOT, check=True)


def test_validation_predictions(finished):
    saved = pd.read_csv(finished.out / rp.PREDICTIONS_FILE, parse_dates=["timestamp"])
    assert list(saved.columns) == ["timestamp", "machine_id", "maintenance_required",
                                   "maintenance_probability", "maintenance_alert"]
    raw = make_raw().iloc[N_TRAIN:N_TRAIN + N_VAL].reset_index(drop=True)
    expected_times = pd.to_datetime(raw["timestamp"], format="%d/%m/%Y %H:%M")
    assert (saved["timestamp"] == expected_times).all()                # validation rows only
    assert (saved["maintenance_required"] == raw["maintenance_required"]).all()
    assert (saved["maintenance_alert"] == (saved["maintenance_probability"] >= 0.7463)).all()


def test_metadata(finished):
    saved = json.loads((finished.out / rp.METADATA_FILE).read_text(encoding="utf-8"))
    assert saved == finished.metadata
    assert saved["model"] == "hist_gradient_boosting" and saved["decision_threshold"] == 0.7463
    assert saved["test_set_evaluated"] is False and "test_metrics" not in saved
    assert {name: part["rows"] for name, part in saved["splits_used"].items()} == {
        "train": N_TRAIN, "validation": N_VAL}
    assert saved["validation_metrics"]["n_rows"] == N_VAL
    assert saved["raw_data"]["sha256"] == hashlib.sha256(finished.raw_csv.read_bytes()).hexdigest()


def test_rerun_is_reproducible_and_replaces_the_outputs(project):
    first = project.run()
    predictions = (project.out / rp.PREDICTIONS_FILE).read_bytes()
    second = project.run()
    assert (project.out / rp.PREDICTIONS_FILE).read_bytes() == predictions
    assert first["validation_metrics"] == second["validation_metrics"]
    assert {path.name for path in project.out.iterdir()} == OUTPUTS


# --- Safeguards: test split and historical records ---------------------------------

def test_only_training_rows_are_fitted(project, monkeypatch):
    fitted = []
    original = Pipeline.fit

    def spy(self, X, y=None, **params):
        fitted.append((list(X.index), list(y.index)))
        return original(self, X, y, **params)
    monkeypatch.setattr(Pipeline, "fit", spy)
    project.run()
    training_rows = list(range(N_TRAIN))
    assert fitted == [(training_rows, training_rows)]                  # one fit, so no tuning either


def test_test_split_cannot_affect_the_run(project):
    """Invalid test labels and extreme test sensors change nothing, so nothing reads them."""
    normal = project.run()
    predictions = (project.out / rp.PREDICTIONS_FILE).read_bytes()

    raw = make_raw()
    test_rows = raw.index[N_TRAIN + N_VAL:]
    raw.loc[test_rows, "maintenance_required"] = 7                     # scoring these would fail
    raw.loc[test_rows, ["temperature", "vibration"]] = 500.0
    project.write(raw)
    poisoned = project.run()

    assert (project.out / rp.PREDICTIONS_FILE).read_bytes() == predictions
    assert poisoned["validation_metrics"] == normal["validation_metrics"]


def test_only_validation_rows_are_scored(project, monkeypatch):
    scored = []
    for name in ("predict_alerts", "evaluate_model"):
        original = getattr(rp, name)
        monkeypatch.setattr(rp, name, lambda model, X, *rest, _f=original: scored.append(list(X.index))
                            or _f(model, X, *rest))
    project.run()
    assert scored == [list(range(N_TRAIN, N_TRAIN + N_VAL))] * 2


def test_historical_records_are_not_changed(project):
    before = snapshot()
    assert any(path.endswith("model_metadata.json") for path in before)
    project.run()
    assert snapshot() == before


@pytest.mark.parametrize("folder", ["saved_model", "docs/results", "src"])
def test_protected_output_folders_are_refused(project, folder, monkeypatch):
    # If the check ever breaks, stop here instead of overwriting the real files.
    def stop(*args):
        raise AssertionError("the pipeline started despite a protected output folder")
    monkeypatch.setattr(rp, "run_cleaning", stop)
    before = snapshot()
    project.out = REPO_ROOT / folder
    with pytest.raises(rp.PipelineError, match="protected folder"):
        project.run()
    assert snapshot() == before
    assert not Path(project.config["paths"]["cleaned_csv"]).exists()   # refused before any work


@pytest.mark.parametrize("key", ["cleaned_csv", "feature_engineered_csv"])
def test_raw_data_cannot_be_overwritten(project, key):
    before = project.raw_csv.read_bytes()
    project.config["paths"][key] = str(project.raw_csv)
    project.write()
    project.fails(ConfigError, "different files")
    assert project.raw_csv.read_bytes() == before


@pytest.mark.parametrize(("key", "value"), [
    ("model", "random_forest"),
    ("feature_set", "B"),
    ("decision_threshold", 0.5),
    ("params", {"learning_rate": 0.1}),
])
def test_changed_frozen_settings_are_refused(project, key, value):
    project.config["final_model"][key] = value
    project.write()
    project.fails(ConfigError, f"differs from the frozen model.*{key}")


@pytest.mark.parametrize(("path", "value"), [
    ("models.hist_gradient_boosting.params.class_weight", None),
    ("models.hist_gradient_boosting.params.l2_regularization", 50.0),
    ("thresholds.temperature", 70.0),
    ("split_boundaries.train_end", 0.8),
    ("evaluation.candidate_feature_sets.D", ["temperature"]),
    ("random_state", 1),
    ("final_model.artifacts.metadata", "other.json"),
])
def test_changed_model_sections_are_refused(project, path, value):
    *parents, key = path.split(".")
    section = project.config
    for parent in parents:
        section = section[parent]
    section[key] = value
    project.write()
    project.fails(ConfigError, f"differs from the frozen model.*{path}")


def test_project_config_keeps_the_evaluated_settings(config):
    """Written out again here, because the project config is the pipeline's reference."""
    assert config["models"]["hist_gradient_boosting"] == {"scale": False, "params": {
        "learning_rate": 0.1, "max_iter": 100, "max_leaf_nodes": 31, "min_samples_leaf": 20,
        "l2_regularization": 0.0, "class_weight": "balanced", "early_stopping": False}}
    assert config["final_model"]["params"] == {
        "learning_rate": 0.05, "max_iter": 100, "max_leaf_nodes": 15, "min_samples_leaf": 100}
    assert config["final_model"]["decision_threshold"] == 0.7463
    assert config["thresholds"] == {"temperature": 90.0, "vibration": 80.0}
    assert config["random_state"] == 42


def test_other_scikit_learn_version_is_refused(project, monkeypatch):
    monkeypatch.setattr(rp.sklearn, "__version__", "0.0.0")
    project.fails(ConfigError, "scikit-learn 0.0.0")


# --- Failures ----------------------------------------------------------------------

def test_missing_raw_file(project):
    project.raw_csv.unlink()
    project.fails(FileNotFoundError, "Raw data not found")


def test_missing_config_file(project):
    project.config_path.unlink()
    project.fails(ConfigError, "Config file not found")


def test_malformed_yaml(project):
    project.config_path.write_text("paths: [unclosed", encoding="utf-8")
    project.fails(yaml.YAMLError, "Check configuration")


@pytest.mark.parametrize("section", ["paths", "columns", "final_model", "split_boundaries"])
def test_missing_config_section(project, section):
    del project.config[section]
    project.write()
    project.fails(ConfigError, section)


@pytest.mark.parametrize("key", ["params", "artifacts"])
def test_malformed_final_model_section(config, monkeypatch, key):
    """The project config itself is broken, so there is no good reference to compare with."""
    broken = copy.deepcopy(config)
    del broken["final_model"][key]
    monkeypatch.setattr(rp, "load_config", lambda: broken)
    with pytest.raises(ConfigError, match=f"malformed.*{key}"):
        rp.check_frozen_settings(broken)


@pytest.mark.parametrize("key", ["raw_csv", "cleaned_csv"])
def test_missing_config_path(project, key):
    del project.config["paths"][key]
    project.write()
    project.fails(ConfigError, key)


@pytest.mark.parametrize("column", ["temperature", "machine_id", "maintenance_required"])
def test_missing_required_column(project, column):
    project.write(make_raw().drop(columns=column))
    project.fails(ValueError, f"Clean raw data.*{column}")


def test_invalid_timestamp(project):
    project.write(make_raw().assign(timestamp="not a date"))
    project.fails(DataValidationError, "Engineer features.*timestamps")


def test_invalid_target_value(project):
    raw = make_raw()
    raw.loc[0, "maintenance_required"] = 2
    project.write(raw)
    project.fails(DataValidationError, "only 0 and 1")


def test_single_class_training_data(project):
    project.write(make_raw().assign(maintenance_required=0))
    project.fails(DataValidationError, "both maintenance_required classes")


def test_failed_run_keeps_the_previous_outputs(project, monkeypatch):
    project.run()
    before = {path.name: path.read_bytes() for path in project.out.iterdir()}

    def broken(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(rp, "load_final_model", broken)
    with pytest.raises(rp.PipelineError, match="Validate and save.*disk full"):
        project.run()
    assert {path.name: path.read_bytes() for path in project.out.iterdir()} == before


@pytest.mark.parametrize("locked", sorted(OUTPUTS))
@pytest.mark.parametrize("earlier_run", [True, False])
def test_locked_output_file_never_leaves_mixed_outputs(project, monkeypatch, locked, earlier_run):
    """E.g. the predictions CSV is open in Excel. The second run uses different data."""
    before = {}
    if earlier_run:
        project.run()
        before = {path.name: path.read_bytes() for path in project.out.iterdir()}
    raw = make_raw()
    raw["temperature"] += 3
    project.write(raw)

    original = rp.os.replace

    def replace(source, target):
        new_file = Path(target) == project.out / locked and Path(source).parent.name != "previous"
        if new_file:
            raise PermissionError("file is open in another program")
        original(source, target)
    monkeypatch.setattr(rp.os, "replace", replace)
    with pytest.raises(rp.PipelineError, match="open in another program"):
        project.run()
    assert {path.name: path.read_bytes() for path in project.out.iterdir()} == before


def test_saved_model_that_predicts_differently_is_refused(project, monkeypatch):
    class OtherModel:
        def predict_proba(self, X):
            return np.zeros((len(X), 2))
    monkeypatch.setattr(rp, "load_final_model", lambda *args: (OtherModel(), {}))
    with pytest.raises(rp.PipelineError, match="does not reproduce"):
        project.run()
    assert not any(project.out.iterdir())


# --- Command line and shell script -------------------------------------------------

def test_command_line_success(project):
    result = subprocess.run(
        [sys.executable, "-m", "src.run_pipeline", "--config", str(project.config_path),
         "--output-dir", str(project.out)], cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "6/6" in result.stdout
    assert {path.name for path in project.out.iterdir()} == OUTPUTS


def test_command_line_failure_returns_an_error_code(project, capsys):
    project.raw_csv.unlink()
    assert rp.main(["--config", str(project.config_path), "--output-dir", str(project.out)]) == 1
    error = capsys.readouterr().err
    assert "ERROR" in error and "Raw data not found" in error and "Traceback" not in error


def test_shell_script_has_lf_endings_and_stops_on_errors():
    script = (REPO_ROOT / "run.sh").read_bytes()
    assert b"\r" not in script
    assert script.startswith(b"#!/usr/bin/env bash\n") and b"set -euo pipefail" in script


def _run_script(project: Project, python: str) -> subprocess.CompletedProcess:
    bash = shutil.which("bash")
    if bash is None or "system32" in bash.lower() or "windowsapps" in bash.lower():   # WSL launcher
        pytest.skip("bash (or Git Bash) is not available.")
    return subprocess.run(
        [bash, (REPO_ROOT / "run.sh").as_posix(), "--config", project.config_path.as_posix(),
         "--output-dir", project.out.as_posix()],
        cwd=project.folder, env={**os.environ, "PYTHON": python}, capture_output=True, text=True)


def test_shell_script_runs_from_another_folder(project):
    result = _run_script(project, Path(sys.executable).as_posix())
    assert result.returncode == 0, result.stderr
    assert "finished successfully" in result.stdout
    assert {path.name for path in project.out.iterdir()} == OUTPUTS


def test_shell_script_reports_a_failed_pipeline(project):
    project.raw_csv.unlink()
    result = _run_script(project, Path(sys.executable).as_posix())
    assert result.returncode == 1
    assert "Raw data not found" in result.stderr and "successfully" not in result.stdout


def test_shell_script_reports_missing_python(project):
    result = _run_script(project, "no-such-python")
    assert result.returncode == 1 and "Python 3.11 or newer not found" in result.stderr
