"""Threshold and feature experiments, kept apart from the production pipeline.

Usage (from the repository root, after ``python -m src.run_pipeline``)::

    python -m src.run_experiments                       both experiments (about 10 minutes)
    python -m src.run_experiments --steps thresholds    one of them

Settings are in config/experiments.yaml. Tables go to a new, timestamped folder
in outputs/ (git-ignored); an existing folder is refused, so results are never overwritten.

Models are fitted on training rows and judged on training folds and validation. The test split
is discarded on loading, and the frozen final model and historical records are never changed.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.modelling.config import REPO_ROOT, load_config
from src.modelling.evaluation import candidate_feature_sets
from src.modelling.experiments import (
    Assessment, ExperimentData, assess, build_candidate, cheapest_thresholds, compare, metrics_at, threshold_table,
)
from src.modelling.final_model import build_final_pipeline
from src.modelling.importance import model_input_importance
from src.modelling.temporal_features import add_temporal_features
from src.run_pipeline import _check_not_protected, check_frozen_settings, load_training_data

EXPERIMENTS_CONFIG = REPO_ROOT / "config" / "experiments.yaml"
FINAL = "hist_gradient_boosting"


@dataclass
class Context:
    """Everything an experiment step needs."""

    config: dict[str, Any]
    settings: dict[str, Any]
    data: ExperimentData
    out: Path
    baseline: Assessment
    final_params: dict[str, Any]
    threshold: float
    columns: list[str] = field(default_factory=list)      # feature set D

    @property
    def seed(self) -> int:
        return self.config["random_state"]

    def params(self, model: str) -> dict[str, Any]:
        return self.final_params if model == FINAL else self.settings["tuned_params"][model]

    def row(self, labels: dict[str, Any], candidate: Assessment, baseline: Assessment) -> dict[str, Any]:
        """Results row: labels, scores, gain over the experimental ``baseline`` and over the frozen model.

        Only the gain over the frozen final model (feature set D) decides ``passes_rule``.
        """
        def gain_over(reference: Assessment) -> dict[str, Any]:
            return compare(reference, candidate, self.data.y_val, self.settings["adoption_rule"],
                           self.settings["bootstrap_repeats"], self.seed)

        over_baseline = gain_over(baseline)
        over_frozen = over_baseline if baseline is self.baseline else gain_over(self.baseline)
        passes = over_frozen["passes_rule"]
        at_frozen = metrics_at(self.data.y_val, candidate.val_scores, self.threshold)
        return {**labels, **candidate.summary, **over_baseline,
                **{f"frozen_{key}": value for key, value in over_frozen.items() if key != "passes_rule"},
                **{f"{key}_at_frozen_threshold": at_frozen[key] for key in ("precision", "recall", "f1")},
                "passes_rule": passes}

    def save(self, table: pd.DataFrame, name: str) -> pd.DataFrame:
        table.round(4).to_csv(self.out / name, index=False)
        return table


def load_experiment_data(config: dict[str, Any]) -> ExperimentData:
    """Training and validation rows with the temporal features; test rows are never kept."""
    parts = load_training_data(config)
    both = add_temporal_features(pd.concat([parts["train"], parts["validation"]]), config)
    train, validation = both.loc[parts["train"].index], both.loc[parts["validation"].index]

    target, stored = config["columns"]["target"], config["columns"]["engineered"]
    # The pipeline rebuilds the stored engineered columns itself, so they are not inputs.
    new = [col for col in both.columns if col not in parts["train"].columns]
    inputs = config["columns"]["model_inputs"] + new
    assert not set(inputs) & {target, *stored, *config["columns"]["leakage"]}
    return ExperimentData(train[inputs], train[target].astype(int), validation[inputs],
                          validation[target].astype(int), train)


# ------------------------------------------------------------
# Steps
# ------------------------------------------------------------

def step_thresholds(ctx: Context) -> None:
    """Precision/recall trade-off of the frozen model on validation."""
    y, scores = ctx.data.y_val, ctx.baseline.val_scores
    table = ctx.save(threshold_table(y, scores, ctx.settings["thresholds"]), "thresholds.csv")
    costs = ctx.save(cheapest_thresholds(y, scores, ctx.settings["miss_costs"]), "threshold_costs.csv")
    _show(table[["threshold", "precision", "recall", "f1", "accuracy", "tp", "false_alarms", "missed_cases", "tn",
                 "extra_alarms_per_extra_catch"]])
    _show(costs[["miss_cost", "threshold", "precision", "recall", "fp", "fn"]])


def step_features(ctx: Context) -> None:
    """Feature groups added to set D, for the final model and then for all three models."""
    groups = ctx.settings["feature_groups"]
    missing = groups["missing"]
    sets = {f"D + {name}": cols for name, cols in groups.items()}
    everything = [col for cols in groups.values() for col in cols]
    sets["D + all groups"] = everything
    # A filled-in gap also reveals that temperature was missing, so groups are compared
    # with and without the plain flag to see what they add beyond it.
    with_flag = {f"D + missing + {name}": missing + cols for name, cols in groups.items() if cols != missing}

    rows = [ctx.row({"model": FINAL, "features": "D", "compared_with": "D"}, ctx.baseline, ctx.baseline)]
    flagged = _assess_columns(ctx, FINAL, missing)
    for name, extra in sets.items():
        candidate = flagged if extra == missing else _assess_columns(ctx, FINAL, extra)
        rows.append(ctx.row({"model": FINAL, "features": name, "compared_with": "D"}, candidate, ctx.baseline))
    for name, extra in with_flag.items():
        rows.append(ctx.row({"model": FINAL, "features": name, "compared_with": "D + missing"},
                            _assess_columns(ctx, FINAL, extra), flagged))
    for model in ctx.settings["tuned_params"]:
        base = _assess_columns(ctx, model, [])
        for name, extra in {"D": [], "D + missing": missing, "D + all groups": everything}.items():
            candidate = base if not extra else _assess_columns(ctx, model, extra)
            rows.append(ctx.row({"model": model, "features": name, "compared_with": "D"}, candidate, base))
    table = ctx.save(pd.DataFrame(rows), "features.csv")

    # How strongly a machine's reading relates to its earlier ones (training rows).
    train, group = ctx.data.train, ctx.config["columns"]["group"]
    signals = ["temperature", "vibration", "vibration_abs", ctx.config["columns"]["target"]]
    memory = pd.DataFrame([{"column": col, **{f"lag_{k}": train[col].corr(train.groupby(group)[col].shift(k))
                                              for k in (1, 2, 5, 10)}} for col in signals])
    ctx.save(memory, "correlation_with_past_readings.csv")
    everything_fitted = _assess_columns(ctx, FINAL, everything).pipeline
    importance = model_input_importance(everything_fitted, ctx.data.X_val, ctx.data.y_val, n_repeats=10,
                                        random_state=ctx.seed).summary.sort_values("rank")
    ctx.save(importance, "feature_importance.csv")
    _show(table[["model", "features", "compared_with", "cv_pr_auc", "val_pr_auc", "train_val_gap", "val_gain",
                 "cv_gain", "folds_improved", "frozen_val_gain", "frozen_val_gain_low", "frozen_val_gain_high",
                 "frozen_cv_gain", "frozen_folds_improved", "passes_rule"]])
    _show(memory)
    _show(importance[["feature", "importance_mean", "importance_std"]].head(10))


STEPS = {"thresholds": step_thresholds, "features": step_features}


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def _assess_columns(ctx: Context, model: str, extra: list[str]) -> Assessment:
    """Assess a model with its tuned settings on set D plus ``extra`` columns."""
    pipeline = build_candidate(model, ctx.columns + extra, ctx.config, ctx.params(model),
                               fill_missing=bool(extra))
    return assess(pipeline, ctx.data, ctx.config)


def _show(table: pd.DataFrame) -> None:
    print(table.to_string(index=False, float_format="{:.4f}".format), end="\n\n", flush=True)


def new_output_dir(output_dir: str | Path | None, default: str) -> Path:
    """Resolve the output folder (default: ``default`` plus the time); refuse an existing or protected one."""
    out = (REPO_ROOT / (output_dir or f"{default}_{datetime.now():%Y%m%d_%H%M%S}")).resolve()
    _check_not_protected(out, "Experiment output")
    if out.exists():
        raise FileExistsError(f"Output folder already exists, choose a new one: {out}")
    return out


def prepare(config_path: str | Path | None = None, settings_path: str | Path = EXPERIMENTS_CONFIG,
            output_dir: str | Path | None = None) -> Context:
    """Check the settings and output folder, load the data and fit the frozen baseline."""
    config = load_config(config_path)
    final = check_frozen_settings(config)
    settings = yaml.safe_load(Path(settings_path).read_text(encoding="utf-8"))

    out = new_output_dir(output_dir, settings["output_dir"])
    data = load_experiment_data(config)
    out.mkdir(parents=True)            # after loading, so a failed start leaves no empty folder
    baseline = assess(build_final_pipeline(config), data, config)
    return Context(config, settings, data, out, baseline, final["params"], final["decision_threshold"],
                   candidate_feature_sets(config)[final["feature_set"]])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the threshold and feature experiments.")
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    parser.add_argument("--output-dir", default=None, help="A new folder (default: outputs/experiments_<time>).")
    args = parser.parse_args(argv)
    try:
        ctx = prepare(output_dir=args.output_dir)
    except (ValueError, OSError) as error:
        print(f"[experiments] ERROR: {error}", file=sys.stderr)
        return 1
    print(f"[experiments] Frozen model: validation PR-AUC {ctx.baseline.summary['val_pr_auc']:.4f}")
    for name in args.steps:
        print(f"\n[experiments] {name}", flush=True)
        STEPS[name](ctx)
    print(f"[experiments] Done. Tables: {ctx.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
