"""Tests for the experiments: comparisons, thresholds, output folders and protection of the test split."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import run_experiments as rx
from src.modelling.config import REPO_ROOT, ConfigError
from src.modelling.experiments import Assessment, best_f1_threshold, compare, metrics_at, threshold_table

RULE = {"min_validation_gain": 0.005, "min_folds_improved": 4}
Y = np.array([0, 1] * 100)


def make(pr_auc: float, folds, scores=None) -> Assessment:
    scores = np.linspace(0, 1, len(Y)) if scores is None else scores
    return Assessment({"val_pr_auc": pr_auc}, np.array(folds, dtype=float), scores, None)


@pytest.mark.parametrize(("pr_auc", "folds", "expected"), [
    (0.610, [0.61] * 5, True),
    (0.604, [0.61] * 5, False),                                # gain too small
    (0.610, [0.61, 0.61, 0.61, 0.59, 0.59], False),            # only 3 folds improved
])
def test_adoption_rule_needs_both_conditions(pr_auc, folds, expected):
    result = compare(make(0.600, [0.60] * 5), make(pr_auc, folds), Y, RULE, repeats=5, seed=0)
    assert result["passes_rule"] is expected


def test_models_must_be_scored_on_the_same_rows_and_folds():
    base = make(0.6, [0.6] * 5)
    with pytest.raises(ValueError, match="same validation rows"):
        compare(base, make(0.6, [0.6] * 5, scores=np.zeros(10)), Y, RULE, 5, 0)
    with pytest.raises(ValueError, match="same training folds"):
        compare(base, make(0.6, [0.6] * 4), Y, RULE, 5, 0)


def test_every_candidate_is_judged_against_the_frozen_model(config):
    """A candidate that beats the frozen model but not its own baseline passes, and the reverse fails."""
    settings = {"adoption_rule": RULE, "bootstrap_repeats": 5}
    data = type("Data", (), {"y_val": Y})
    frozen, strong, weak = make(0.600, [0.60] * 5), make(0.620, [0.62] * 5), make(0.500, [0.50] * 5)
    ctx = rx.Context(config, settings, data, None, frozen, {}, 0.7463)

    row = ctx.row({}, make(0.610, [0.61] * 5), strong)
    assert row["val_gain"] == pytest.approx(-0.01) and row["frozen_val_gain"] == pytest.approx(0.01)
    assert row["frozen_folds_improved"] == 5 and row["folds_improved"] == 0
    assert row["passes_rule"] is True

    row = ctx.row({}, make(0.550, [0.55] * 5), weak)
    assert row["val_gain"] > 0 > row["frozen_val_gain"]
    assert row["passes_rule"] is False


def test_test_rows_cannot_affect_the_experiments(config, fe_csv_path, tmp_path):
    """Corrupt every test row: the loaded experiment data must not change."""
    normal = rx.load_experiment_data(config)
    stored = pd.read_csv(fe_csv_path)
    test_rows = stored["data_split"] == "test"
    stored.loc[test_rows, "maintenance_required"] = 7
    stored.loc[test_rows, ["temperature", "vibration", "vibration_abs"]] = 500.0
    path = tmp_path / "corrupted.csv"
    stored.to_csv(path, index=False)
    corrupted = rx.load_experiment_data({**config, "paths": {**config["paths"], "feature_engineered_csv": path}})

    for name in ("X_train", "y_train", "X_val", "y_val"):
        left, right = getattr(normal, name), getattr(corrupted, name)
        assert not set(left.index) & set(stored.index[test_rows])
        (pd.testing.assert_frame_equal if left.ndim == 2 else pd.testing.assert_series_equal)(left, right)
    assert (len(normal.X_train), len(normal.X_val)) == (70_000, 15_000)


# --- Thresholds --------------------------------------------------------------------

SCORES, LABELS = np.array([0.9, 0.8, 0.8, 0.3, 0.1]), np.array([1, 1, 0, 1, 0])


def test_metrics_at_a_threshold_include_scores_equal_to_it():
    metrics = metrics_at(LABELS, SCORES, 0.8)
    assert [metrics[key] for key in ("tp", "fp", "fn", "tn")] == [2, 1, 1, 1]
    assert metrics["accuracy"] == pytest.approx(3 / 5)


def test_threshold_table_counts_the_price_of_extra_catches():
    table = threshold_table(LABELS, SCORES, [0.3, 0.8, 0.9]).set_index("threshold")
    assert list(table["tp"]) == [3, 2, 1] and list(table["false_alarms"]) == [1, 1, 0]
    assert table.loc[0.3, "extra_alarms_per_extra_catch"] == pytest.approx(1 / 2)
    assert np.isnan(table.loc[0.9, "extra_alarms_per_extra_catch"])


def test_best_f1_threshold_treats_equal_scores_together():
    best, curve = best_f1_threshold(LABELS, SCORES)
    assert best == 0.3                                         # 3 caught, 1 false alarm: F1 = 6/7
    assert list(curve["threshold"]) == [0.9, 0.8, 0.3, 0.1]
    assert curve["f1"].max() == pytest.approx(6 / 7)


# --- Output folder -----------------------------------------------------------------

@pytest.fixture
def no_work(monkeypatch):
    """Fail if an experiment gets as far as loading data."""
    def stop(*args):
        raise AssertionError("the experiment started despite an unsafe output folder")
    monkeypatch.setattr(rx, "load_experiment_data", stop)


def test_existing_output_folder_is_refused(tmp_path, no_work, capsys):
    (tmp_path / "features.csv").write_text("earlier result", encoding="utf-8")
    assert rx.main(["--output-dir", str(tmp_path)]) == 1
    assert "already exists" in capsys.readouterr().err
    assert [path.name for path in tmp_path.iterdir()] == ["features.csv"]
    assert (tmp_path / "features.csv").read_text(encoding="utf-8") == "earlier result"


@pytest.mark.parametrize("folder", ["docs/results/new", "saved_model/new", "src/new"])
def test_protected_output_folder_is_refused(no_work, folder):
    with pytest.raises(ConfigError, match="protected folder"):
        rx.prepare(output_dir=folder)
    assert not (REPO_ROOT / folder).exists()


def test_project_root_is_refused_as_output_folder(no_work):
    with pytest.raises(FileExistsError):
        rx.prepare(output_dir=REPO_ROOT)


def test_default_output_folder_is_new_and_git_ignored():
    out = rx.new_output_dir(None, "outputs/experiments")
    assert out.parent == (REPO_ROOT / "outputs").resolve()
    assert out.name.startswith("experiments_20") and not out.exists()


def test_failed_start_leaves_no_folder(tmp_path, monkeypatch):
    def fail(*args):
        raise FileNotFoundError("no data")
    monkeypatch.setattr(rx, "load_experiment_data", fail)
    assert rx.main(["--output-dir", str(tmp_path / "new")]) == 1
    assert not (tmp_path / "new").exists()
