"""Run the initial Week 7 model experiments.

Usage (from the repository root)::

    python -m src.modelling.run_training
    python -m src.modelling.run_training --config path/to/other.yaml

Fits the three baselines and the 3 models x 3 feature sets on the TRAINING
split, evaluates them on training and validation, and writes the results CSV
and comparison figure configured under ``experiment.outputs``.

The test split is loaded by ``prepare_datasets`` but is never passed on: this
script does no tuning, model selection, threshold choice or test evaluation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import REPO_ROOT, load_config
from .data import prepare_datasets
from .plots import plot_initial_comparison
from .training import run_initial_experiments

SUMMARY_COLUMNS = ["model", "feature_set", "pr_auc", "roc_auc", "precision", "recall", "f1", "fit_seconds"]


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def save_results(results: pd.DataFrame, path: str | Path) -> Path:
    """Write the results table with rounded values (fit time to 3 dp, metrics to 4 dp)."""
    path = _resolve(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = results.copy()
    metric_cols = ["threshold", "pr_auc", "roc_auc", "precision", "recall", "f1", "alert_rate"]
    out[metric_cols] = out[metric_cols].round(4)
    out["fit_seconds"] = out["fit_seconds"].round(3)
    out.to_csv(path, index=False)
    return path


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Run the initial (untuned) model experiments.")
    parser.add_argument("--config", default=None, help="Path to a modelling YAML config.")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    outputs = config["experiment"]["outputs"]
    threshold = config["experiment"]["default_threshold"]

    print("Loading data and fitting pipelines on the training split ...")
    data = prepare_datasets(config)
    results, _ = run_initial_experiments(
        data.X_train, data.y_train, data.X_val, data.y_val, config, verbose=True
    )

    csv_path = save_results(results, outputs["results_csv"])
    fig_path = plot_initial_comparison(results, _resolve(outputs["figure"]), threshold)

    validation = results[results["split"] == "validation"][SUMMARY_COLUMNS]
    with pd.option_context("display.width", 140, "display.float_format", "{:.4f}".format):
        print(f"\nValidation results (provisional threshold {threshold:g} for probabilistic models):")
        print(validation.to_string(index=False))
    print(f"\nResults: {_display(csv_path)}")
    print(f"Figure:  {_display(fig_path)}")
    return results


def _display(path: Path) -> str:
    """Path relative to the repo when inside it, otherwise the absolute path."""
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


if __name__ == "__main__":
    main()
