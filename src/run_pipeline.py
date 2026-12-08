"""End-to-end training pipeline: raw CSV -> trained final model.

Usage (from the repository root)::

    python -m src.run_pipeline
    python -m src.run_pipeline --config path/to/other.yaml --output-dir path/to/folder

Stages: config -> cleaning -> feature engineering -> load train/validation ->
train -> validate and save. Every stage reuses the existing project modules.

The final model is frozen and its test evaluation is already on record, so this
pipeline does no tuning, never scores the test split, and writes only to the
data files named in the config and to its own output folder:

    outputs/final_model.joblib           fitted pipeline (preprocessing + model)
    outputs/validation_predictions.csv   probability and alert per validation reading
    outputs/run_metadata.json            settings, data and validation metrics of this run
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import platform
import sys
import tempfile
import traceback
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.pipeline import Pipeline

from src.clean_machine_readings import REPORT_FILE, run_cleaning
from src.feature_engineering import run_feature_engineering, split_boundaries
from src.modelling.config import DEFAULT_CONFIG_PATH, REPO_ROOT, ConfigError, load_config
from src.modelling.data import (
    DataValidationError,
    build_xy,
    load_feature_engineered_data,
    restore_missing_temperature,
    split_by_data_split,
)
from src.modelling.final_model import (
    build_final_pipeline,
    final_settings,
    load_final_model,
    predict_alerts,
    save_final_model,
)
from src.modelling.metrics import evaluate_model

DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs"
MODEL_FILE = "final_model.joblib"
PREDICTIONS_FILE = "validation_predictions.csv"
METADATA_FILE = "run_metadata.json"
OUTPUT_FILES = (MODEL_FILE, PREDICTIONS_FILE, METADATA_FILE)

# Historical records and source files: the pipeline must never write here.
PROTECTED_DIRS = ("docs", "saved_model", "src", "tests", "config", "notebooks", ".git")

# Marks an absent setting. Not None: `class_weight: null` is a real value that changes the model.
NOT_SET = "<not set>"

# Committed record of the evaluated final model (read only).
RECORD_PATH = REPO_ROOT / "saved_model" / "model_metadata.json"

# Approved settings of the final model, by position in the config. They repeat
# config/modelling.yaml on purpose: editing that file must not change the model
# without this list being changed, and reviewed, as well.
FROZEN_SETTINGS: dict[str, Any] = {
    "final_model.model": "hist_gradient_boosting",
    "final_model.feature_set": "D",
    "final_model.params": {
        "learning_rate": 0.05, "max_iter": 100, "max_leaf_nodes": 15, "min_samples_leaf": 100,
    },
    "final_model.decision_threshold": 0.7463,
    "final_model.artifacts": {
        "model": "saved_model/final_model.joblib", "metadata": "saved_model/model_metadata.json",
    },
    # Base settings; final_model.params above takes priority over these.
    "models.hist_gradient_boosting": {
        "scale": False,
        "params": {
            "learning_rate": 0.1, "max_iter": 100, "max_leaf_nodes": 31, "min_samples_leaf": 20,
            "l2_regularization": 0.0, "class_weight": "balanced", "early_stopping": False,
        },
    },
    "evaluation.candidate_feature_sets.D": [
        "temperature", "vibration_abs", "high_temperature", "high_vibration",
    ],
    "thresholds": {"temperature": 90.0, "vibration": 80.0},
    "split_boundaries": {"train_end": 0.70, "validation_end": 0.85},
    "splits": {"train": "train", "validation": "validation", "test": "test"},
    "columns": {
        "target": "maintenance_required",
        "timestamp": "timestamp",
        "split": "data_split",
        "group": "machine_id",
        "imputed": "temperature",
        "missing_indicator": "temperature_missing",
        "model_inputs": ["machine_id", "temperature", "vibration", "vibration_abs", "humidity",
                         "pressure", "energy_consumption", "temperature_missing"],
        "leakage": ["machine_status", "anomaly_flag", "predicted_remaining_life", "failure_type",
                    "downtime_risk"],
        "engineered": ["high_temperature", "temperature_excess", "high_vibration",
                       "vibration_excess", "combined_sensor_risk"],
    },
    "random_state": 42,
}


class PipelineError(RuntimeError):
    """Raised when a pipeline stage fails; the original error is its ``__cause__``."""


@contextlib.contextmanager
def _stage(name: str) -> Iterator[None]:
    """Announce a stage and name it in the error if it fails."""
    print(f"[pipeline] {name} ...", flush=True)
    try:
        yield
    except Exception as error:
        raise PipelineError(f"Stage '{name}' failed: {type(error).__name__}: {error}") from error


# ------------------------------------------------------------
# Checks made before anything is written
# ------------------------------------------------------------

def _differences(current: Any, frozen: Any, name: str) -> list[str]:
    """Describe every value in ``current`` that differs from ``frozen``."""
    if isinstance(current, dict) and isinstance(frozen, dict):
        return [line for key in {**frozen, **current}
                for line in _differences(current.get(key, NOT_SET), frozen.get(key, NOT_SET), f"{name}.{key}")]
    return [] if current == frozen else [f"{name}: {current!r} (frozen: {frozen!r})"]


def _config_value(config: dict[str, Any], dotted_key: str) -> Any:
    """Look up e.g. ``final_model.params``; NOT_SET if any part is missing."""
    value: Any = config
    for key in dotted_key.split("."):
        value = value.get(key, NOT_SET) if isinstance(value, dict) else NOT_SET
    return value


def _refuse(changed: list[str]) -> None:
    if changed:
        raise ConfigError("Config differs from the frozen model - " + "; ".join(changed))


def check_frozen_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Return the final model settings; refuse any that differ from the approved model."""
    _refuse([line for key, frozen in FROZEN_SETTINGS.items()
             for line in _differences(_config_value(config, key), frozen, key)])
    settings = final_settings(config)

    # The approved settings must also agree with the record of the evaluated model.
    if not RECORD_PATH.is_file():
        raise ConfigError(f"Record of the frozen final model not found: {RECORD_PATH}")
    record = json.loads(RECORD_PATH.read_text(encoding="utf-8"))
    current = {**{key: settings[key] for key in ("model", "feature_set", "params", "decision_threshold")},
               "model_columns": settings["columns"],
               "random_state": config["random_state"]}
    _refuse([line for key, value in current.items()
             for line in _differences(value, record.get(key, NOT_SET), key)])

    if sklearn.__version__ != record["scikit_learn_version"]:
        raise ConfigError(
            f"scikit-learn {sklearn.__version__} is installed but the frozen model needs "
            f"{record['scikit_learn_version']}. Run: pip install -r requirements.txt")
    return settings


def _check_not_protected(path: Path, what: str) -> None:
    for name in PROTECTED_DIRS:
        if path.is_relative_to((REPO_ROOT / name).resolve()):
            raise ConfigError(f"{what} must not be inside the protected folder {name}/: {path}")


def check_paths(config: dict[str, Any], output_dir: Path) -> None:
    """Check that the raw data exists and that no output can overwrite data or records."""
    paths = config["paths"]
    missing = [key for key in ("raw_csv", "cleaned_csv") if key not in paths]
    if missing:
        raise ConfigError(f"paths is missing required keys: {missing}")

    raw = paths["raw_csv"].resolve()
    if not raw.is_file():
        raise FileNotFoundError(f"Raw data not found: {raw}")

    report = _cleaning_report_path(config)
    written = [paths["cleaned_csv"], paths["feature_engineered_csv"], report,
               *(output_dir / name for name in OUTPUT_FILES)]
    written = [path.resolve() for path in written]
    if len({raw, *written}) != len(written) + 1:
        raise ConfigError("The raw data and every pipeline output must be different files.")
    for path in written:
        _check_not_protected(path, "Pipeline output")
        # README.md, the notebooks and the Docker files are directly in the root.
        if path.parent == REPO_ROOT.resolve():
            raise ConfigError(f"Pipeline output must not be directly in the project root: {path}")
    for key in ("cleaned_csv", "feature_engineered_csv"):
        if paths[key].suffix.lower() != ".csv":
            raise ConfigError(f"paths.{key} must be a .csv file: {paths[key]}")


def _cleaning_report_path(config: dict[str, Any]) -> Path:
    return config["paths"]["cleaned_csv"].parent / REPORT_FILE.name


# ------------------------------------------------------------
# Stages
# ------------------------------------------------------------

def load_training_data(config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Return the full rows of the train and validation splits; test rows are discarded."""
    df = restore_missing_temperature(load_feature_engineered_data(config), config)
    parts = split_by_data_split(df, config)
    parts = {name: parts[name] for name in ("train", "validation")}

    target = config["columns"]["target"]
    for name, part in parts.items():
        if part[target].nunique() < 2:
            raise DataValidationError(f"The {name} split needs both {target} classes (0 and 1).")
    return parts


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _run_details(config: dict[str, Any], config_path: Path, parts: dict[str, pd.DataFrame],
                 metrics: dict[str, Any], started_at: str) -> dict[str, Any]:
    """Run-specific metadata, added to the model settings by ``save_final_model``."""
    columns = config["columns"]
    raw = config["paths"]["raw_csv"]
    return {
        "started_at_utc": started_at,
        "config": {"file": config_path.name, "sha256": _sha256(config_path)},
        "raw_data": {"file": raw.name, "sha256": _sha256(raw)},
        "splits_used": {
            name: {"rows": len(part),
                   "positives": int(part[columns["target"]].sum()),
                   "from": str(part[columns["timestamp"]].min()),
                   "to": str(part[columns["timestamp"]].max())}
            for name, part in parts.items()
        },
        "validation_metrics": metrics,
        "test_set_evaluated": False,
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "numpy": np.__version__},
    }


def _replace_outputs(staging: Path, output_dir: Path) -> None:
    """Move the new files into place; if one is locked, put every earlier file back."""
    backup = staging / "previous"
    backup.mkdir()
    placed = []
    try:
        for name in OUTPUT_FILES:
            if (output_dir / name).exists():
                os.replace(output_dir / name, backup / name)
            os.replace(staging / name, output_dir / name)
            placed.append(name)
    except BaseException:
        for name in OUTPUT_FILES:
            if (backup / name).exists():
                os.replace(backup / name, output_dir / name)
            elif name in placed:
                (output_dir / name).unlink()
        raise


def save_outputs(pipeline: Pipeline, config: dict[str, Any], details: dict[str, Any],
                 predictions: pd.DataFrame, X_val: pd.DataFrame, output_dir: Path) -> dict[str, Any]:
    """Save model, predictions and metadata, replacing earlier outputs only if all succeed."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir, prefix=".tmp_") as tmp:
        staging = Path(tmp)
        metadata = save_final_model(pipeline, config, details,
                                    staging / MODEL_FILE, staging / METADATA_FILE)
        predictions.to_csv(staging / PREDICTIONS_FILE, index=False)

        reloaded, _ = load_final_model(staging / MODEL_FILE, staging / METADATA_FILE, config)
        if not np.array_equal(reloaded.predict_proba(X_val), pipeline.predict_proba(X_val)):
            raise RuntimeError("The saved model does not reproduce the trained model's predictions.")

        _replace_outputs(staging, output_dir)
    return metadata


def run_pipeline(config_path: str | Path | None = None,
                 output_dir: str | Path | None = None) -> dict[str, Any]:
    """Run every stage and return the run metadata. Raises :class:`PipelineError` on failure."""
    config_path = Path(config_path or DEFAULT_CONFIG_PATH)
    output_dir = Path(output_dir or DEFAULT_OUTPUT_DIR).resolve()
    started_at = _utc_now()

    # With pyarrow installed, pandas would put pyarrow strings inside the saved model,
    # which then could not be loaded with requirements.txt alone.
    with pd.option_context("mode.string_storage", "python"):
        with _stage("1/6 Check configuration"):
            config = load_config(config_path)
            settings = check_frozen_settings(config)
            split_boundaries(config)
            check_paths(config, output_dir)
            threshold = settings["decision_threshold"]

        with _stage("2/6 Clean raw data"):
            # The full report is saved to a file, so it is not repeated on screen.
            with contextlib.redirect_stdout(io.StringIO()):
                run_cleaning(config["paths"]["raw_csv"], config["paths"]["cleaned_csv"],
                             _cleaning_report_path(config))

        with _stage("3/6 Engineer features"):
            run_feature_engineering(config)

        with _stage("4/6 Load training and validation data"):
            parts = load_training_data(config)
            X_train, y_train = build_xy(parts["train"], config)
            X_val, y_val = build_xy(parts["validation"], config)
            print(f"           train {len(X_train):,} rows, validation {len(X_val):,} rows")

        with _stage("5/6 Train the frozen final model"):
            pipeline = build_final_pipeline(config).fit(X_train, y_train)

        with _stage("6/6 Validate and save"):
            columns = config["columns"]
            identifiers = [columns["timestamp"], columns["group"], columns["target"]]
            predictions = parts["validation"][identifiers].join(
                predict_alerts(pipeline, X_val, threshold))
            metrics = evaluate_model(pipeline, X_val, y_val, threshold)
            details = _run_details(config, config_path, parts, metrics, started_at)
            metadata = save_outputs(pipeline, config, details, predictions, X_val, output_dir)

    print(f"[pipeline] Validation at threshold {threshold}: PR-AUC {metrics['pr_auc']:.4f}, "
          f"precision {metrics['precision']:.3f}, recall {metrics['recall']:.3f}, "
          f"F1 {metrics['f1']:.3f}")
    print(f"[pipeline] Done. Outputs saved to: {output_dir}")
    return metadata


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point. Returns 0 on success and 1 if a stage failed."""
    parser = argparse.ArgumentParser(description="Run the end-to-end training pipeline.")
    parser.add_argument("--config", default=None, help="Path to a modelling YAML config.")
    parser.add_argument("--output-dir", default=None, help="Folder for the outputs (default: outputs/).")
    args = parser.parse_args(argv)

    try:
        run_pipeline(args.config, args.output_dir)
    except PipelineError as error:
        # Bad input, files or settings need only the message; anything else is a bug.
        if not isinstance(error.__cause__, (ValueError, OSError, yaml.YAMLError)):
            traceback.print_exception(error)
        print(f"[pipeline] ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
