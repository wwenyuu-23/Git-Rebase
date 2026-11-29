"""Load and validate the modelling configuration (``config/modelling.yaml``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# src/modelling/config.py -> parents[2] is the repository root.
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "modelling.yaml"

# Top-level sections and column roles every config must define.
REQUIRED_SECTIONS = ("paths", "columns", "splits", "thresholds", "feature_sets")
REQUIRED_COLUMN_KEYS = (
    "target", "timestamp", "split", "group", "imputed", "missing_indicator",
    "model_inputs", "leakage", "engineered",
)
REQUIRED_SPLIT_KEYS = ("train", "validation", "test")
REQUIRED_THRESHOLD_KEYS = ("temperature", "vibration")


class ConfigError(ValueError):
    """Raised when the modelling configuration is missing or invalid."""


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read the YAML config, validate it and resolve relative paths.

    Parameters
    ----------
    path:
        Config file to read. Defaults to ``config/modelling.yaml`` in the repo.

    Returns
    -------
    dict
        The configuration. Entries under ``paths`` are converted to absolute
        :class:`pathlib.Path` objects resolved against the repository root.
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")

    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    validate_config(config)

    config["paths"] = {
        name: (REPO_ROOT / value) if not Path(value).is_absolute() else Path(value)
        for name, value in config["paths"].items()
    }
    return config


def validate_config(config: Any) -> None:
    """Raise :class:`ConfigError` if a required key is missing or inconsistent."""
    if not isinstance(config, dict):
        raise ConfigError("Config must be a mapping at the top level.")

    _require_keys(config, REQUIRED_SECTIONS, "config")
    _require_keys(config["columns"], REQUIRED_COLUMN_KEYS, "columns")
    _require_keys(config["splits"], REQUIRED_SPLIT_KEYS, "splits")
    _require_keys(config["thresholds"], REQUIRED_THRESHOLD_KEYS, "thresholds")
    if "feature_engineered_csv" not in config["paths"]:
        raise ConfigError("paths.feature_engineered_csv is required.")

    for name, value in config["thresholds"].items():
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ConfigError(f"thresholds.{name} must be a number, got {value!r}.")

    columns = config["columns"]
    forbidden = set(columns["leakage"]) | {
        columns["target"], columns["timestamp"], columns["split"],
    }
    leaked_inputs = forbidden & set(columns["model_inputs"])
    if leaked_inputs:
        raise ConfigError(f"model_inputs contains forbidden columns: {sorted(leaked_inputs)}")

    feature_sets = config["feature_sets"]
    if not isinstance(feature_sets, dict) or not feature_sets:
        raise ConfigError("feature_sets must be a non-empty mapping.")
    for name, cols in feature_sets.items():
        if not cols:
            raise ConfigError(f"feature_sets.{name} is empty.")
        leaked = (forbidden | {columns["group"]}) & set(cols)
        if leaked:
            raise ConfigError(f"feature_sets.{name} contains forbidden columns: {sorted(leaked)}")


def _require_keys(section: Any, keys: tuple[str, ...], where: str) -> None:
    if not isinstance(section, dict):
        raise ConfigError(f"{where} must be a mapping.")
    missing = [key for key in keys if key not in section]
    if missing:
        raise ConfigError(f"{where} is missing required keys: {missing}")
