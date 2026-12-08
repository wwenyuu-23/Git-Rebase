"""Estimate what re-checking missing temperatures could add to the frozen model's alerts.

Usage (after ``python -m src.run_pipeline``)::

    python -m src.recheck_experiment

Results go to a new, timestamped folder in outputs/; an existing folder is refused.

Trains nothing: it reads the frozen model's saved validation predictions. Rates are estimated
from training rows and applied to validation; the test split is discarded on loading.
The true missing temperatures are unknown, so every re-check result is an ESTIMATE.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from src.modelling.config import REPO_ROOT, load_config
from src.modelling.experiments import metrics_at
from src.run_experiments import new_output_dir
from src.run_pipeline import load_training_data

DRAWS = 200_000
LOWER_THRESHOLD = 0.45


def interval(draws: np.ndarray) -> dict[str, float]:
    """Mean and 95% interval of simulated values."""
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"mean": float(draws.mean()), "low": float(low), "high": float(high)}


def rate_draws(successes: int, total: int, rng: np.random.Generator) -> np.ndarray:
    """Plausible values of a rate, given the counts seen (Beta distribution, Jeffreys prior)."""
    return rng.beta(successes + 0.5, total - successes + 0.5, DRAWS)


def hidden_rates(train: pd.DataFrame, config: dict[str, Any], rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Two estimates of the share of missing temperatures (vibration normal) that were over the limit.

    * ``known readings``: share over the limit among readings with a temperature.
    * ``maintenance excess``: how much more often readings without a temperature need
      maintenance than readings whose temperature is known to be normal.
    """
    target = config["columns"]["target"]
    quiet = train[train["vibration_abs"] <= config["thresholds"]["vibration"]]
    missing, known = quiet[quiet["temperature"].isna()], quiet[quiet["temperature"].notna()]
    hot = known["temperature"] > config["thresholds"]["temperature"]
    normal = known[~hot]
    unknown_rate = rate_draws(int(missing[target].sum()), len(missing), rng)
    normal_rate = rate_draws(int(normal[target].sum()), len(normal), rng)
    return {"known readings": rate_draws(int(hot.sum()), len(hot), rng),
            "maintenance excess": np.clip((unknown_rate - normal_rate) / (1 - normal_rate), 0, 1)}


def missingness_checks(train: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Do readings with and without a temperature differ in anything we can see?"""
    missing = train["temperature"].isna()
    ordered = train.sort_values(["machine_id", "timestamp"])
    previous_hot = ordered.groupby("machine_id")["temperature"].shift() > config["thresholds"]["temperature"]
    factors = {"vibration over limit": train["vibration_abs"] > config["thresholds"]["vibration"],
               "maintenance required": train[config["columns"]["target"]], "machine": train["machine_id"],
               "hour of day": train["timestamp"].dt.hour, "week":
               train["timestamp"].dt.isocalendar().week.astype(int), "previous reading over 90": previous_hot}
    rows = []
    for name, values in factors.items():
        rates = missing.groupby(values).mean()
        rows.append({"factor": name, "lowest_missing_share": rates.min(), "highest_missing_share": rates.max(),
                     "p_value": chi2_contingency(pd.crosstab(values, missing)).pvalue})
    return pd.DataFrame(rows)


def persistence(train: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """After a reading over the temperature limit, how often is the machine's next one over it too?"""
    limit = config["thresholds"]["temperature"]
    ordered = train.sort_values(["machine_id", "timestamp"])
    by_machine = ordered.groupby("machine_id")
    previous = by_machine["temperature"].shift()
    minutes = (ordered["timestamp"] - by_machine["timestamp"].shift()).dt.total_seconds() / 60
    both = ordered["temperature"].notna() & previous.notna()
    rows = []
    for low, high in ((0, 2), (2, 5), (5, 15), (15, 60)):
        pairs = both & (minutes > low) & (minutes <= high)
        after_hot = pairs & (previous > limit)
        rows.append({"minutes_later": f"over {low} to {high}", "pairs_after_hot": int(after_hot.sum()),
                     "hot_again": (ordered.loc[after_hot, "temperature"] > limit).mean(),
                     "hot_any_reading": (ordered.loc[pairs, "temperature"] > limit).mean()})
    return pd.DataFrame(rows)


def run(predictions_path: Path, out: Path) -> dict[str, Any]:
    """Estimate the re-check policy, save the tables to the new folder ``out`` and return the summary."""
    config = load_config()
    parts = load_training_data(config)
    train, validation = parts["train"], parts["validation"]
    predictions = pd.read_csv(predictions_path, parse_dates=["timestamp"])
    keys = ["timestamp", "machine_id", "maintenance_required"]
    if not predictions[keys].reset_index(drop=True).equals(validation[keys].reset_index(drop=True)):
        raise ValueError("The predictions do not match the validation rows.")

    y, scores = predictions["maintenance_required"].to_numpy(), predictions["maintenance_probability"].to_numpy()
    frozen_threshold = config["final_model"]["decision_threshold"]
    frozen, lowered = metrics_at(y, scores, frozen_threshold), metrics_at(y, scores, LOWER_THRESHOLD)
    record = json.loads((REPO_ROOT / "saved_model" / "model_metadata.json").read_text(encoding="utf-8"))
    if any(frozen[key] != record["validation_metrics"][key] for key in ("tp", "fp", "fn", "tn")):
        raise ValueError("The predictions do not reproduce the recorded validation result.")

    recheck = validation["temperature"].isna().to_numpy() & (scores < frozen_threshold)
    cases, count, hidden_cases = int(y.sum()), int(recheck.sum()), int(y[recheck].sum())
    rng = np.random.default_rng(config["random_state"])
    rates = hidden_rates(train, config, rng)

    # Share of readings to re-check, for a future period of the same length.
    to_check = train["temperature"].isna() & (train["vibration_abs"] <= config["thresholds"]["vibration"])
    future_count = rng.binomial(len(validation), rate_draws(int(to_check.sum()), len(train), rng))

    estimates = []
    for name, rate in rates.items():
        found = rng.binomial(count, rate)
        estimates.append({"estimate": name, **{f"hidden_share_{k}": v for k, v in interval(rate).items()},
                          **{f"extra_cases_{k}": v for k, v in interval(found).items()},
                          **{f"recall_{k}": v for k, v in interval((frozen["tp"] + found) / cases).items()},
                          "rechecks_per_case": count / found.mean(),
                          **{f"future_extra_cases_{k}": v
                             for k, v in interval(rng.binomial(future_count, rate)).items()}})

    # If a later re-check is unrelated to the missed reading, an over-limit result lands on a
    # case that really needed maintenance only as often as any re-checked reading does.
    alerts = rng.binomial(count, rates["known readings"])
    correct = rng.binomial(alerts, hidden_cases / count)
    late = {"recall": interval((frozen["tp"] + correct) / cases), "extra_cases": interval(correct),
            "alerts_without_a_case": interval(alerts - correct)}

    known_hot = train[train["temperature"] > config["thresholds"]["temperature"]]
    summary = {
        "predictions_file": predictions_path.name, "test_set_evaluated": False, "draws": DRAWS,
        "measured": {"frozen": frozen, f"threshold_{LOWER_THRESHOLD}": lowered, "cases": cases,
                     "rechecks": count, "cases_among_rechecks": hidden_cases},
        "estimated_later_recheck_unrelated": late,
        "future_rechecks_per_15000": interval(future_count),
        "break_even_hidden_share": (lowered["tp"] - frozen["tp"]) / count,
        "train_hot_readings": len(known_hot), "train_hot_readings_healthy": int((known_hot["maintenance_required"] == 0).sum()),
        # If 0 of n were healthy, the true rate is below this with 95% confidence.
        "healthy_rate_upper_bound": 1 - 0.05 ** (1 / len(known_hot)),
    }
    out.mkdir(parents=True)                    # only once everything has succeeded
    estimates = pd.DataFrame(estimates)
    estimates.to_csv(out / "recheck_estimates.csv", index=False)
    missingness_checks(train, config).to_csv(out / "missingness_checks.csv", index=False)
    persistence(train, config).to_csv(out / "persistence.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Estimate the value of re-checking missing temperatures.")
    parser.add_argument("--predictions", type=Path, default=REPO_ROOT / "outputs" / "validation_predictions.csv")
    parser.add_argument("--output-dir", default=None, help="A new folder (default: outputs/experiments_recheck_<time>).")
    args = parser.parse_args(argv)
    try:
        out = new_output_dir(args.output_dir, "outputs/experiments_recheck")
        run(args.predictions, out)
    except (ValueError, OSError) as error:
        print(f"[recheck] ERROR: {error}", file=sys.stderr)
        return 1
    print(f"[recheck] Done. Results: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
