"""Visualizations for the classification experiment."""
# %% plot_imports
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from src.experiment import Evaluation, METRIC_NAMES

COLORS = {0: "#4477AA", 1: "#CC6677"}


# %% plots
def save_figure(fig: Figure, path: Path, show: bool = False) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_eda(df: pd.DataFrame, output: Path, show: bool = False) -> None:
    output.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    counts = df["target"].value_counts().reindex([0, 1])
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bars = ax.bar(
        ["Доброякісна (0)", "Злоякісна (1)"], counts,
        color=list(COLORS.values()),
    )
    ax.bar_label(bars, padding=4)
    ax.set(title="Баланс класів", ylabel="Кількість записів",
           ylim=(0, counts.max() * 1.15))
    save_figure(fig, output / "class_balance.png", show)

    features = ["mean radius", "mean area", "mean smoothness"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.7))
    for ax, feature in zip(axes, features):
        sns.histplot(data=df, x=feature, hue="target", bins=25,
                     palette=COLORS, ax=ax, legend=False)
        ax.set_ylabel("Кількість")
    fig.suptitle("Ознаки різних масштабів (синій — 0, рожевий — 1)")
    save_figure(fig, output / "feature_scales.png", show)


def plot_evaluation(
    evaluation: Evaluation, output: Path, show: bool = False
) -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.8))
    vmax = max(matrix.max() for matrix in evaluation.matrices.values())
    for ax, (name, matrix) in zip(axes.flat, evaluation.matrices.items()):
        sns.heatmap(
            matrix, annot=True, fmt="d", vmin=0, vmax=vmax, cmap="Blues",
            cbar=False, xticklabels=["0", "1"], yticklabels=["0", "1"], ax=ax,
        )
        ax.set(title=name, xlabel="Прогнозований клас", ylabel="Фактичний клас")
    save_figure(fig, output / "confusion_matrices.png", show)

    fig, ax = plt.subplots(figsize=(10.5, 4.7))
    evaluation.metrics[METRIC_NAMES].plot.bar(
        ax=ax, rot=0, color=["#4477AA", "#228833", "#CC6677", "#AA3377"]
    )
    ax.set(title="Якість на тестовій вибірці", ylim=(0, 1.16),
           ylabel="Значення метрики", xlabel="")
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3, rotation=90)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13),
              ncol=4, frameon=False)
    save_figure(fig, output / "model_comparison.png", show)


def plot_cv(summary: pd.DataFrame, output: Path, show: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.8))
    positions = np.arange(len(summary))
    ax.errorbar(
        positions, summary["F1_mean"], yerr=summary["F1_std"],
        fmt="o", color="#4477AA", capsize=5,
    )
    for position, (_, row) in zip(positions, summary.iterrows()):
        ax.annotate(f"{row.F1_mean:.3f}",
                    (position, row.F1_mean + row.F1_std),
                    xytext=(0, 7), textcoords="offset points", ha="center")
    ax.set(xticks=positions, xticklabels=summary.index, ylim=(0.86, 1.04),
           xlim=(-0.45, len(summary) - 0.55),
           ylabel="F1 (mean ± std)",
           title="П’ятикратна крос-валідація на train")
    save_figure(fig, output / "cv_f1.png", show)
