"""Build, save, load and apply the frozen final model (Stage 4).

The final configuration lives in ``config/modelling.yaml`` under ``final_model``
and was frozen on the validation split before the test split was used. The
saved artefact is the WHOLE pipeline (impute -> engineer -> select -> model),
so new raw sensor readings can be passed in directly.

Usage::

    from src.modelling.final_model import load_final_model, predict_alerts
    # Files written by ``python -m src.run_pipeline``
    pipeline, metadata = load_final_model("outputs/final_model.joblib", "outputs/run_metadata.json")
    alerts = predict_alerts(pipeline, new_readings, metadata["decision_threshold"])
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline

from .config import REPO_ROOT, ConfigError
from .evaluation import candidate_feature_sets
from .models import build_model_pipeline


def final_settings(config: dict[str, Any]) -> dict[str, Any]:
    """The frozen ``final_model`` section with its feature columns resolved and checked."""
    settings = config.get("final_model")
    if not settings:
        raise ConfigError("config has no final_model section.")
    all_sets = {**config["feature_sets"], **candidate_feature_sets(config)}
    if settings["feature_set"] not in all_sets:
        raise ConfigError(f"Unknown final feature set {settings['feature_set']!r}.")
    threshold = float(settings["decision_threshold"])
    if not 0.0 < threshold < 1.0:
        raise ConfigError("final_model.decision_threshold must be between 0 and 1.")
    return {**settings, "decision_threshold": threshold, "columns": list(all_sets[settings["feature_set"]])}


def build_final_pipeline(config: dict[str, Any]) -> Pipeline:
    """Unfitted final pipeline: the project's standard pipeline with the frozen settings."""
    settings = final_settings(config)
    return build_model_pipeline(settings["model"], settings["columns"], config, settings["params"])


def predict_alerts(pipeline: Pipeline, X: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Probability of maintenance and the alert decision (1 if probability >= threshold)."""
    probability = pipeline.predict_proba(X)[:, 1]
    return pd.DataFrame({"maintenance_probability": probability,
                         "maintenance_alert": (probability >= threshold).astype(int)}, index=X.index)


def _artifact_paths(config: dict[str, Any]) -> tuple[Path, Path]:
    artifacts = config["final_model"]["artifacts"]
    return REPO_ROOT / artifacts["model"], REPO_ROOT / artifacts["metadata"]


def save_final_model(pipeline: Pipeline, config: dict[str, Any], extra: dict[str, Any] | None = None,
                     model_path: Path | None = None, metadata_path: Path | None = None) -> dict[str, Any]:
    """Save the fitted pipeline (joblib) and a JSON metadata record next to it."""
    settings = final_settings(config)
    default_model, default_meta = _artifact_paths(config)
    model_path, metadata_path = Path(model_path or default_model), Path(metadata_path or default_meta)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    metadata = {
        "model": settings["model"],
        "feature_set": settings["feature_set"],
        "model_columns": settings["columns"],
        "required_input_columns": list(config["columns"]["model_inputs"]),
        "params": settings["params"],
        "decision_threshold": settings["decision_threshold"],
        "pipeline_steps": [name for name, _ in pipeline.steps],
        "scikit_learn_version": sklearn.__version__,
        "random_state": config["random_state"],
        "saved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_file": model_path.name,
        **(extra or {}),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return metadata


def load_final_model(model_path: Path | None = None, metadata_path: Path | None = None,
                     config: dict[str, Any] | None = None) -> tuple[Pipeline, dict[str, Any]]:
    """Load the saved pipeline and metadata; refuse a different scikit-learn version."""
    if model_path is None or metadata_path is None:
        from .config import load_config
        default_model, default_meta = _artifact_paths(config or load_config())
        model_path, metadata_path = model_path or default_model, metadata_path or default_meta
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    if metadata["scikit_learn_version"] != sklearn.__version__:
        raise RuntimeError(
            f"Model was saved with scikit-learn {metadata['scikit_learn_version']} but "
            f"{sklearn.__version__} is installed. Run: pip install -r requirements.txt")
    return joblib.load(model_path), metadata


__all__ = ["build_final_pipeline", "final_settings", "load_final_model", "predict_alerts", "save_final_model"]
