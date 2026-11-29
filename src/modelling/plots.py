"""Figures for the model experiments (static PNGs for docs and slides).

Colours: the first three slots of a validated categorical palette (checked
with all pairs for colour-vision deficiency). The aqua slot is below 3:1
contrast on the light surface, so every bar also carries a value label and
the results CSV acts as the table view.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")                      # file output only; no display needed
import matplotlib.pyplot as plt            # noqa: E402
import pandas as pd                        # noqa: E402

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
REFERENCE = "#8a8984"
FEATURE_SET_COLOURS = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a"}
MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "HistGradientBoosting",
}
MODEL_MARKERS = {"logistic_regression": "o", "random_forest": "s", "hist_gradient_boosting": "D"}


def _style_axis(ax, title: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT_PRIMARY, fontweight="semibold", pad=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_initial_comparison(results: pd.DataFrame, path: str | Path, threshold: float) -> Path:
    """Three panels: validation PR-AUC, train-vs-validation PR-AUC, and the
    validation operating point at the provisional threshold vs the rule."""
    models = [m for m in MODEL_LABELS if m in set(results["model"])]
    sets = [s for s in FEATURE_SET_COLOURS if s in set(results["feature_set"])]
    val = results[results["split"] == "validation"]
    train = results[results["split"] == "train"]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [1.15, 1.15, 1]})
    bar_h, gap = 0.24, 0.03

    # Panel 1 - validation PR-AUC (threshold-independent).
    ax = axes[0]
    for i, model in enumerate(models):
        for j, fs in enumerate(sets):
            row = val[(val.model == model) & (val.feature_set == fs)]
            if row.empty:
                continue
            y = i + (j - 1) * (bar_h + gap)
            value = row.pr_auc.iloc[0]
            ax.barh(y, value, height=bar_h, color=FEATURE_SET_COLOURS[fs],
                    label=f"Feature set {fs}" if i == 0 else None)
            ax.text(value + 0.008, y, f"{value:.3f}", va="center", fontsize=8, color=TEXT_PRIMARY)
    prior = val.loc[val.model == "dummy_prior", "pr_auc"]
    if not prior.empty:
        ax.axvline(prior.iloc[0], color=REFERENCE, linestyle="--", linewidth=1)
        ax.text(prior.iloc[0] + 0.006, len(models) - 0.45, f"no-skill (dummy prior) {prior.iloc[0]:.3f}",
                fontsize=8, color=TEXT_SECONDARY)
    ax.set_yticks(range(len(models)), [MODEL_LABELS[m] for m in models])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("PR-AUC (average precision), validation", color=TEXT_SECONDARY, fontsize=9)
    _style_axis(ax, "Validation PR-AUC by model and feature set")
    ax.legend(loc="lower right", frameon=False, fontsize=8, labelcolor=TEXT_PRIMARY)

    # Panel 2 - train vs validation PR-AUC (gap = overfitting signal).
    ax = axes[1]
    labels, y = [], 0
    for model in models:
        for fs in sets:
            t = train[(train.model == model) & (train.feature_set == fs)]
            v = val[(val.model == model) & (val.feature_set == fs)]
            if t.empty or v.empty:
                continue
            colour = FEATURE_SET_COLOURS[fs]
            ax.plot([v.pr_auc.iloc[0], t.pr_auc.iloc[0]], [y, y], color=GRID, linewidth=2, zorder=1)
            ax.scatter(t.pr_auc.iloc[0], y, s=60, facecolor=SURFACE, edgecolor=colour, linewidth=2, zorder=3)
            ax.scatter(v.pr_auc.iloc[0], y, s=60, color=colour, edgecolor=SURFACE, linewidth=2, zorder=3)
            labels.append(f"{MODEL_LABELS[model]} · {fs}")
            y += 1
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("PR-AUC (hollow = train, filled = validation)", color=TEXT_SECONDARY, fontsize=9)
    _style_axis(ax, "Train vs validation PR-AUC")

    # Panel 3 - validation operating point at the provisional threshold vs the rule.
    ax = axes[2]
    for model in models:
        for fs in sets:
            v = val[(val.model == model) & (val.feature_set == fs)]
            if v.empty:
                continue
            ax.scatter(v.recall.iloc[0], v.precision.iloc[0], s=70, marker=MODEL_MARKERS[model],
                       color=FEATURE_SET_COLOURS[fs], edgecolor=SURFACE, linewidth=1.5, zorder=3)
    rule = val[val.model == "threshold_rule"]
    if not rule.empty:
        ax.scatter(rule.recall.iloc[0], rule.precision.iloc[0], s=160, marker="*",
                   color=TEXT_PRIMARY, edgecolor=SURFACE, linewidth=1, zorder=4)
        ax.annotate("threshold rule", (rule.recall.iloc[0], rule.precision.iloc[0]),
                    xytext=(8, -4), textcoords="offset points", fontsize=8, color=TEXT_PRIMARY)
    handles = [plt.Line2D([], [], linestyle="", marker=MODEL_MARKERS[m], color=TEXT_SECONDARY,
                          markersize=7, label=MODEL_LABELS[m]) for m in models]
    handles += [plt.Line2D([], [], linestyle="", marker="s", color=FEATURE_SET_COLOURS[s],
                           markersize=7, label=f"Feature set {s}") for s in sets]
    ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=8, labelcolor=TEXT_PRIMARY)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Recall (validation)", color=TEXT_SECONDARY, fontsize=9)
    ax.set_ylabel("Precision (validation)", color=TEXT_SECONDARY, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    _style_axis(ax, f"Validation operating point (provisional threshold {threshold:g})")

    fig.suptitle("Initial model comparison - untuned models, training and validation splits only (no test data)",
                 x=0.01, ha="left", fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path
