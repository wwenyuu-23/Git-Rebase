"""Tests for the temperature re-check estimate."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import recheck_experiment as rc
from src.modelling.data import build_xy
from src.modelling.final_model import build_final_pipeline, predict_alerts
from src.run_pipeline import load_training_data

NAN = np.nan


def rng() -> np.random.Generator:
    return np.random.default_rng(0)


def rows(count: int, temperature: float, cases: int, vibration: float = 50.0) -> pd.DataFrame:
    """``count`` identical readings, of which ``cases`` need maintenance."""
    return pd.DataFrame({"temperature": temperature, "vibration_abs": vibration,
                         "maintenance_required": [1] * cases + [0] * (count - cases)})


# --- Building blocks ---------------------------------------------------------------

def test_interval():
    result = rc.interval(np.arange(1001))
    assert result == {"mean": 500.0, "low": 25.0, "high": 975.0}


def test_rate_draws_centre_on_the_rate_and_narrow_with_more_data():
    few, many = rc.rate_draws(10, 100, rng()), rc.rate_draws(1000, 10_000, rng())
    assert few.mean() == pytest.approx(0.1, abs=0.01) and many.mean() == pytest.approx(0.1, abs=0.001)
    assert many.std() < few.std() / 5
    assert ((few > 0) & (few < 1)).all()


def test_hidden_rates_match_a_worked_example(config):
    """10% of known readings are hot. Missing ones need maintenance 19% of the time, normal ones 10%."""
    train = pd.concat([rows(1000, 95, 1000), rows(9000, 75, 900), rows(10_000, NAN, 1900)])
    rates = rc.hidden_rates(train, config, rng())
    assert rates["known readings"].mean() == pytest.approx(0.10, abs=0.002)
    assert rates["maintenance excess"].mean() == pytest.approx((0.19 - 0.10) / 0.90, abs=0.002)


def test_hidden_rates_ignore_readings_that_already_alert_on_vibration(config):
    quiet = pd.concat([rows(1000, 95, 1000), rows(9000, 75, 900), rows(10_000, NAN, 1900)])
    loud = pd.concat([rows(5000, 95, 5000, vibration=90), rows(5000, NAN, 5000, vibration=90)])
    alone, both = rc.hidden_rates(quiet, config, rng()), rc.hidden_rates(pd.concat([quiet, loud]), config, rng())
    for name in alone:
        np.testing.assert_array_equal(alone[name], both[name])


def test_hidden_rate_is_never_negative(config):
    train = pd.concat([rows(100, 95, 100), rows(1000, 75, 500), rows(1000, NAN, 10)])
    assert (rc.hidden_rates(train, config, rng())["maintenance excess"] == 0).all()


def test_exactly_at_the_limit_is_not_hot(config):
    train = pd.concat([rows(1000, 90, 0), rows(1000, NAN, 0)])
    assert rc.hidden_rates(train, config, rng())["known readings"].mean() < 0.002


def test_missingness_checks_find_a_pattern_only_where_there_is_one(config):
    n, random = 4000, rng()
    train = pd.DataFrame({"timestamp": pd.date_range("2025-01-01", periods=n, freq="5min"),
                          "machine_id": random.integers(1, 5, n), "temperature": 75.0,
                          "vibration_abs": random.uniform(40, 100, n),
                          "maintenance_required": random.integers(0, 2, n)})
    train.loc[train.index % 2 == 0, "temperature"] = 95.0
    train.loc[(train["machine_id"] == 1) & (random.random(n) < 0.5), "temperature"] = NAN     # only machine 1
    table = rc.missingness_checks(train, config).set_index("factor")
    assert table.loc["machine", "p_value"] < 1e-6
    assert table.loc["machine", "highest_missing_share"] == pytest.approx(0.5, abs=0.05)
    assert table.loc["maintenance required", "p_value"] > 0.01


def test_persistence_compares_each_machine_with_its_own_previous_reading(config):
    def machine(number, temperatures):
        return pd.DataFrame({"timestamp": pd.date_range("2025-01-01", periods=len(temperatures), freq="2min"),
                             "machine_id": number, "temperature": temperatures})
    # Machine 1: hot then hot, then normal. Machine 2: hot, then missing (not counted), then normal.
    train = pd.concat([machine(1, [95, 95, 70]), machine(2, [95, NAN, 70])]).sample(frac=1, random_state=0)
    first = rc.persistence(train, config).iloc[0]
    assert first["pairs_after_hot"] == 2 and first["hot_again"] == pytest.approx(0.5)
    assert first["hot_any_reading"] == pytest.approx(0.5)


# --- Whole experiment on the project data ------------------------------------------

@pytest.fixture(scope="module")
def predictions(config, fe_csv_path):
    """The frozen model's validation predictions, as src.run_pipeline saves them."""
    parts = load_training_data(config)
    X_val, _ = build_xy(parts["validation"], config)
    pipeline = build_final_pipeline(config).fit(*build_xy(parts["train"], config))
    alerts = predict_alerts(pipeline, X_val, config["final_model"]["decision_threshold"])
    return parts["validation"][["timestamp", "machine_id", "maintenance_required"]].join(alerts)


def test_documented_results(predictions, tmp_path):
    """The figures in docs/temperature_recheck_experiment.md."""
    path, out = tmp_path / "predictions.csv", tmp_path / "out"
    predictions.to_csv(path, index=False)
    summary = rc.run(path, out)

    measured = summary["measured"]
    assert [measured["frozen"][key] for key in ("tp", "fp", "fn", "tn")] == [1239, 0, 1778, 11983]
    assert [measured["threshold_0.45"][key] for key in ("tp", "fp")] == [1298, 244]
    assert (measured["rechecks"], measured["cases_among_rechecks"]) == (2055, 398)
    assert (summary["train_hot_readings"], summary["train_hot_readings_healthy"]) == (4065, 0)
    assert summary["break_even_hidden_share"] == pytest.approx(59 / 2055)
    assert summary["test_set_evaluated"] is False

    table = pd.read_csv(out / "recheck_estimates.csv").set_index("estimate")
    documented = {"known readings": ([0.457, 0.449, 0.464], [139, 117, 162]),
                  "maintenance excess": ([0.451, 0.442, 0.461], [122, 95, 151])}
    for name, (recall, cases) in documented.items():
        row = table.loc[name]
        np.testing.assert_allclose(row[["recall_mean", "recall_low", "recall_high"]].astype(float), recall, atol=0.001)
        np.testing.assert_allclose(row[["extra_cases_mean", "extra_cases_low", "extra_cases_high"]].astype(float),
                                   cases, atol=1.5)
    late = summary["estimated_later_recheck_unrelated"]
    assert late["recall"]["mean"] == pytest.approx(0.420, abs=0.001)
    assert late["alerts_without_a_case"]["mean"] == pytest.approx(112, abs=1.5)
    assert {path.name for path in out.iterdir()} == {
        "recheck_estimates.csv", "missingness_checks.csv", "persistence.csv", "summary.json"}
    assert str(tmp_path) not in (out / "summary.json").read_text(encoding="utf-8")            # no local paths


@pytest.mark.parametrize(("change", "message"), [
    (lambda df: df.iloc[::-1], "do not match the validation rows"),
    (lambda df: df.iloc[:-1], "do not match the validation rows"),
    (lambda df: df.assign(maintenance_probability=0.9), "do not reproduce the recorded validation result"),
])
def test_wrong_predictions_are_refused_and_leave_no_folder(predictions, tmp_path, capsys, change, message):
    path, out = tmp_path / "predictions.csv", tmp_path / "out"
    change(predictions).to_csv(path, index=False)
    assert rc.main(["--predictions", str(path), "--output-dir", str(out)]) == 1
    assert message in capsys.readouterr().err
    assert not out.exists()


# --- Output folder -----------------------------------------------------------------

@pytest.mark.parametrize(("folder", "message"), [(None, "already exists"), ("saved_model/new", "protected folder")])
def test_unsafe_output_folder_is_refused_before_any_work(tmp_path, monkeypatch, capsys, folder, message):
    def stop(*args):
        raise AssertionError("the experiment started despite an unsafe output folder")
    monkeypatch.setattr(rc, "run", stop)
    assert rc.main(["--output-dir", folder or str(tmp_path)]) == 1
    assert message in capsys.readouterr().err
