"""Shared chart style and plotting helpers, so every figure in the notebook, report and slides looks the same."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from churn import config

# Categorical slots, always used in this order (a colour-blind-safe sequence).
BLUE = "#257de0"  # slot 1: customers who stayed / the main series
ORANGE = "#f47230"  # slot 2: customers who churned
AQUA = "#00b894"  # slot 3
MUTED = "#c2c2c2"  # de-emphasised series
INK = "#191919"  # primary text
INK_2 = "#666666"  # secondary text, reference lines
GRID = "#e7e7e7"

STAYED_CHURNED = {0: BLUE, 1: ORANGE}
SEQUENTIAL_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = mpl.colors.LinearSegmentedColormap.from_list("blue_gray_red", ["#1757ac", "#efefef", "#dc3c3d"])


def set_style() -> None:
    """Quiet, consistent matplotlib defaults: light hairline grid, thin lines, grey axis text."""
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 14,  # room for reference-line labels above the plot area
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "text.color": INK,
        }
    )


def save(fig: plt.Figure, name: str, folder: Path = config.FIGURES_DIR) -> Path:
    """Save a figure as PNG in results/figures/ and return the path."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path)
    return path


def reference_line(ax: plt.Axes, value: float, label: str, horizontal: bool = False, label_at: str = "right") -> None:
    """Dashed grey reference line (e.g. the overall churn rate) with its name and value.

    A vertical line is labelled just above the plot area, so the label never covers the data. A horizontal
    line is labelled just below the line, at the right or left end (``label_at``).
    """
    style = dict(fontsize=8.5, color=INK_2, textcoords="offset points", annotation_clip=False)
    if horizontal:
        ax.axhline(value, color=INK_2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=3)
        at_right = label_at == "right"
        ax.annotate(label, xy=(1 if at_right else 0, value), xycoords=("axes fraction", "data"),
                    xytext=(-2 if at_right else 2, -4), ha="right" if at_right else "left", va="top", **style)
    else:
        ax.axvline(value, color=INK_2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=3)
        ax.annotate(label, xy=(value, 1), xycoords=("data", "axes fraction"), xytext=(0, 3), ha="center",
                    va="bottom", **style)


def churn_rate_bars(ax: plt.Axes, table: pd.DataFrame, overall_rate: float, title: str) -> None:
    """Horizontal bars of churn rate per category, with the share of customers in each label."""
    table = table.sort_values("churn_rate")
    labels = [f"{idx}  ({share:.0%} of customers)" for idx, share in zip(table.index, table["share_of_customers"])]
    ax.barh(labels, table["churn_rate"], color=ORANGE, height=0.55)
    for y, rate in enumerate(table["churn_rate"]):
        ax.text(rate + 0.008, y, f"{rate:.0%}", va="center", fontsize=9, color=INK)
    reference_line(ax, overall_rate, f"overall {overall_rate:.0%}")
    ax.set_xlim(0, max(0.6, table["churn_rate"].max() + 0.1))
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.set_title(title)
    ax.set_xlabel("Churn rate")


def roc_pr_curves(results: dict[str, np.ndarray], y_true, highlight: list[str]) -> plt.Figure:
    """ROC and precision-recall curves side by side; the highlighted models in colour, the rest in grey."""
    colours = dict(zip(highlight, [BLUE, ORANGE, AQUA]))
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.6))
    ordered = [m for m in results if m not in colours] + [m for m in highlight if m in results]
    for name in ordered:
        proba = results[name]
        colour = colours.get(name, MUTED)
        width = 2 if name in colours else 1.2
        label = name if name in colours else None
        fpr, tpr, _ = roc_curve(y_true, proba)
        ax_roc.plot(fpr, tpr, color=colour, linewidth=width, label=label, zorder=3 if label else 2)
        precision, recall, _ = precision_recall_curve(y_true, proba)
        # Steps, not straight lines: linear interpolation overstates precision between thresholds.
        ax_pr.plot(recall, precision, color=colour, linewidth=width, label=label, zorder=3 if label else 2,
                   drawstyle="steps-post")
    ax_roc.plot([0, 1], [0, 1], color=INK_2, linewidth=1.2, linestyle=(0, (6, 4)))
    ax_roc.text(0.62, 0.55, "random guess", color=INK_2, fontsize=8.5, rotation=0)
    base_rate = float(np.mean(y_true))
    reference_line(ax_pr, base_rate, f"churn rate {base_rate:.0%} (random guess)", horizontal=True, label_at="left")
    ax_roc.set(title="ROC curve (test set)", xlabel="False positive rate", ylabel="True positive rate (recall)")
    ax_pr.set(title="Precision-recall curve (test set)", xlabel="Recall", ylabel="Precision", ylim=(0, 1.02))
    handles = [mpl.lines.Line2D([], [], color=MUTED, linewidth=1.2, label="other models")]
    for ax in (ax_roc, ax_pr):
        ax.legend(handles=ax.get_legend_handles_labels()[0] + handles, loc="lower right" if ax is ax_roc else "upper right")
    fig.tight_layout()
    return fig


def confusion_matrix_plot(ax: plt.Axes, counts: dict, title: str) -> None:
    """2x2 confusion matrix with counts and row percentages."""
    matrix = np.array([[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]])
    ax.imshow(matrix, cmap=mpl.colors.ListedColormap(SEQUENTIAL_BLUE), vmin=0, vmax=matrix.max() * 1.15)
    for (i, j), value in np.ndenumerate(matrix):
        share = value / matrix[i].sum()
        colour = "white" if value > matrix.max() * 0.5 else INK
        ax.text(j, i, f"{value}\n{share:.0%} of row", ha="center", va="center", fontsize=10, color=colour)
    ax.set_xticks([0, 1], ["Predicted stay", "Predicted churn"])
    ax.set_yticks([0, 1], ["Actually stayed", "Actually churned"])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title)


def calibration_plot(ax: plt.Axes, results: dict[str, np.ndarray], y_true, highlight: list[str]) -> None:
    """Reliability diagram: predicted risk against observed churn rate in 10 bins."""
    colours = dict(zip(highlight, [BLUE, ORANGE, AQUA]))
    ax.plot([0, 1], [0, 1], color=INK_2, linewidth=1.2, linestyle=(0, (6, 4)), label="perfect calibration")
    for name in highlight:
        observed, predicted = calibration_curve(y_true, results[name], n_bins=10, strategy="quantile")
        ax.plot(predicted, observed, marker="o", markersize=5, color=colours[name], label=name,
                markeredgecolor="white", markeredgewidth=1.5)
    ax.set(xlabel="Mean predicted churn risk", ylabel="Observed churn rate", xlim=(0, 1), ylim=(0, 1))
    ax.set_title("Calibration (test set, 10 equal-size bins)")
    ax.legend(loc="upper left")
