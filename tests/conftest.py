"""Shared pytest fixtures for the modelling data-preparation tests."""

from __future__ import annotations

import pandas as pd
import pytest

from src.modelling.config import REPO_ROOT, load_config
from src.modelling.data import load_feature_engineered_data, prepare_datasets

RAW_CSV = REPO_ROOT / "data" / "proj_machine_readings.csv"


@pytest.fixture(scope="session")
def config():
    return load_config()


@pytest.fixture(scope="session")
def fe_csv_path(config):
    path = config["paths"]["feature_engineered_csv"]
    if not path.is_file():
        pytest.skip(
            f"{path.name} not found - run src/clean_machine_readings.py and "
            "02_feature_engineering.ipynb first."
        )
    return path


@pytest.fixture(scope="session")
def fe_frame(config, fe_csv_path):
    """The feature-engineered CSV exactly as stored (imputed temperatures)."""
    return load_feature_engineered_data(config)


@pytest.fixture(scope="session")
def datasets(config, fe_csv_path):
    return prepare_datasets(config)


@pytest.fixture(scope="session")
def raw_frame():
    if not RAW_CSV.is_file():
        pytest.skip("Raw CSV data/proj_machine_readings.csv not found.")
    return pd.read_csv(RAW_CSV)
