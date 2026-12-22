"""Exploratory data analysis. Saves charts to the visualizations folder.

Run:  python src/exploratory_analysis.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
if __name__ == "__main__":
    matplotlib.use("Agg")  # save files without opening windows
import matplotlib.pyplot as plt
import seaborn as sns

import config
from src.data_preprocessing import DataError, load_dataset, missing_value_report


def plot_class_distribution(frame):
    figure, axis = plt.subplots(figsize=(6, 4))
    counts = frame[config.TARGET].value_counts().sort_index()
    bars = axis.bar(["Legitimate", "Fraud"], counts.reindex([0, 1], fill_value=0),
                    color=["#2563eb", "#dc2626"])
    axis.bar_label(bars, fmt="{:,.0f}")
    axis.set_yscale("log")
    axis.set_title("Class distribution (log scale)")
    axis.set_ylabel("Transactions")
    return figure


def plot_amount_and_time(frame):
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    labelled = frame.assign(Type=frame[config.TARGET].map({0: "Legitimate", 1: "Fraud"}),
                            Hour=frame["Time"] / 3600)
    sns.histplot(labelled, x="Amount", bins=60, log_scale=(False, True), ax=axes[0, 0])
    axes[0, 0].set_title("Transaction amounts")
    sns.boxplot(labelled, x="Type", y="Amount", showfliers=False, ax=axes[0, 1])
    axes[0, 1].set_title("Amount by class (outliers hidden)")
    sns.histplot(labelled, x="Hour", bins=48, ax=axes[1, 0])
    axes[1, 0].set_title("Transactions over time")
    sns.histplot(labelled, x="Hour", hue="Type", bins=48, stat="density",
                 common_norm=False, element="step", ax=axes[1, 1])
    axes[1, 1].set_title("Time pattern by class")
    figure.tight_layout()
    return figure


def plot_correlation_heatmap(frame):
    figure, axis = plt.subplots(figsize=(12, 10))
    sns.heatmap(frame[config.FEATURES + [config.TARGET]].corr(), cmap="coolwarm",
                center=0, ax=axis)
    axis.set_title("Feature correlation")
    figure.tight_layout()
    return figure


def run_eda(frame):
    """Create all charts and a short text summary."""
    config.FIGURES_DIR.mkdir(exist_ok=True)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    charts = {
        "class_distribution": plot_class_distribution,
        "amount_and_time": plot_amount_and_time,
        "correlation_heatmap": plot_correlation_heatmap,
    }
    for name, draw in charts.items():
        figure = draw(frame)
        figure.savefig(config.FIGURES_DIR / f"{name}.png", dpi=130, bbox_inches="tight")
        plt.close(figure)

    missing_value_report(frame).to_csv(config.RESULTS_DIR / "missing_values.csv")
    frauds = int(frame[config.TARGET].sum())
    summary = (
        f"Rows: {len(frame):,}\nColumns: {frame.shape[1]}\n"
        f"Fraud transactions: {frauds:,} ({frauds / len(frame):.3%})\n"
        f"Missing values: {int(frame.isna().sum().sum())}\n"
        f"Duplicate rows: {int(frame.duplicated().sum()):,}\n"
    )
    (config.RESULTS_DIR / "eda_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    try:
        run_eda(load_dataset())
    except DataError as error:
        sys.exit(f"ERROR: {error}")
