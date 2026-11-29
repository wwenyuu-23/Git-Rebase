"""Tests for the training command: outputs are written and the test split is never touched."""

from __future__ import annotations

import copy

import pandas as pd
import pytest
import yaml

from src.modelling import run_training
from src.modelling.data import DatasetSplits
from src.modelling.training import RESULT_COLUMNS


class _TestSetGuard:
    """Stands in for the test split; any use of it fails the test."""

    def _fail(self, *args, **kwargs):
        raise AssertionError("The test split was accessed during model training.")

    __getattr__ = __getitem__ = __len__ = __iter__ = __array__ = _fail


@pytest.fixture
def cli_run(datasets, config, tmp_path, monkeypatch):
    small = DatasetSplits(
        X_train=datasets.X_train.iloc[:2000], y_train=datasets.y_train.iloc[:2000],
        X_val=datasets.X_val.iloc[:600], y_val=datasets.y_val.iloc[:600],
        X_test=_TestSetGuard(), y_test=_TestSetGuard(),
    )
    monkeypatch.setattr(run_training, "prepare_datasets", lambda cfg: small)

    cfg = copy.deepcopy(config)
    cfg["paths"] = {k: str(v) for k, v in cfg["paths"].items()}
    cfg["experiment"]["outputs"] = {
        "results_csv": str(tmp_path / "results.csv"),
        "figure": str(tmp_path / "figure.png"),
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    results = run_training.main(["--config", str(config_path)])
    return results, tmp_path


def test_command_never_uses_the_test_split(cli_run):
    results, _ = cli_run                                 # _TestSetGuard would have raised
    assert set(results["split"]) == {"train", "validation"}


def test_command_writes_results_csv_and_figure(cli_run):
    results, out_dir = cli_run
    saved = pd.read_csv(out_dir / "results.csv")
    assert list(saved.columns) == RESULT_COLUMNS
    assert len(saved) == len(results) == 24
    assert (out_dir / "figure.png").stat().st_size > 10_000
