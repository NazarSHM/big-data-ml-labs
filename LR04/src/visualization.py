"""Plots for the Wine experiment."""
# %% plot_imports
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

# %% plots
def finish(fig, output: Path, filename: str, show: bool = False) -> None:
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / filename, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_eda(X, X_scaled, output, show=False):
    sns.set_theme(style="whitegrid", context="notebook")
    features = ["proline", "nonflavanoid_phenols", "alcohol", "hue"]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), layout="constrained")
    for col, name in enumerate(features):
        sns.histplot(X[name], bins=14, ax=axes[0, col], color="#32658c")
        axes[0, col].set_title(name)
        axes[0, col].set_xlabel("")
        axes[0, col].set_ylabel("Кількість" if col == 0 else "")
        sns.boxplot(x=X[name], ax=axes[1, col], color="#9abed5", width=0.45)
        axes[1, col].set_xlabel(name)
    finish(fig, output, "feature_distributions.png", show)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    order = X.std(ddof=0).sort_values().index
    axes[0].barh(order, X.std(ddof=0).loc[order], color="#32658c")
    axes[0].set_xscale("log")
    axes[0].set_title("До масштабування")
    axes[0].set_xlabel("Стандартне відхилення (лог. шкала)")
    axes[1].barh(order, X_scaled.std(ddof=0).loc[order], color="#3a8b76")
    axes[1].set_xlim(0, 1.15)
    axes[1].set_title("Після масштабування")
    axes[1].set_xlabel("Стандартне відхилення")
    axes[1].set_yticks([])
    finish(fig, output, "feature_scales.png", show)


def plot_pca_variance(variance, n90, output, show=False):
    x = variance["component"]
    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    ax.bar(x, 100 * variance["explained_variance_ratio"], color="#a6c4d7",
           label="Окрема компонента")
    ax.plot(x, 100 * variance["cumulative_variance"], marker="o",
            color="#24577a", label="Накопичена дисперсія")
    ax.axhline(90, color="#a14a36", linestyle="--", label="90%")
    ax.axvline(n90, color="#3a8b76", linestyle=":", label=f"{n90} компонент")
    ax.set(xticks=x, ylim=(0, 105), xlabel="Кількість компонент", ylabel="Дисперсія, %")
    ax.legend(loc="center right")
    finish(fig, output, "pca_variance.png", show)


def plot_k_selection(scan, chosen, elbow, output, show=False):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    axes[0].plot(scan["k"], scan["inertia"], "o-", color="#32658c")
    axes[0].axvline(elbow, color="#3a8b76", ls=":", label=f"Лікоть: k={elbow}")
    axes[0].set(xlabel="k", ylabel="Inertia", title="Метод ліктя", xticks=scan["k"])
    axes[0].legend()
    axes[1].plot(scan["k"], scan["silhouette"], "o-", color="#32658c")
    axes[1].set(xlabel="k", ylabel="Silhouette", title="Коефіцієнт силуету", xticks=scan["k"])
    axes[1].axvline(chosen, color="#a14a36", ls="--", label=f"Обрано k={chosen}")
    axes[1].legend()
    finish(fig, output, "k_selection.png", show)


def plot_pca_projection(scores, variance, y_true, models, output, show=False):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharex=True, sharey=True,
                             layout="constrained")
    palettes = sns.color_palette("colorblind", n_colors=max(3, models["scaled"].n_clusters))
    groups = [(y_true.to_numpy(), "Справжні сорти", "Сорт"),
              (models["scaled"].labels_, "K-means: стандартизовані", "Кластер"),
              (models["raw"].labels_, "K-means: без масштабування", "Кластер")]
    for ax, (labels, title, prefix) in zip(axes, groups):
        for label in np.unique(labels):
            mask = labels == label
            ax.scatter(scores.loc[mask, "PC1"], scores.loc[mask, "PC2"], s=33,
                       alpha=.8, color=palettes[int(label)], label=f"{prefix} {label}",
                       edgecolors="white", linewidths=.35)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(f"PC1 ({100 * variance.iloc[0]['explained_variance_ratio']:.1f}%)")
        ax.legend(loc="best", fontsize=8)
    axes[0].set_ylabel(f"PC2 ({100 * variance.iloc[1]['explained_variance_ratio']:.1f}%)")
    finish(fig, output, "pca_comparison.png", show)


def plot_true_projection(scores, variance, y_true, output, show=False):
    fig, ax = plt.subplots(figsize=(6.3, 4.8), layout="constrained")
    for label, color in zip(sorted(y_true.unique()), sns.color_palette("colorblind", 3)):
        group = scores.loc[y_true == label]
        ax.scatter(group["PC1"], group["PC2"], label=f"Сорт {label}",
                   color=color, alpha=.8, s=35)
    ax.set(xlabel=f"PC1 ({100 * variance.iloc[0]['explained_variance_ratio']:.1f}%)",
           ylabel=f"PC2 ({100 * variance.iloc[1]['explained_variance_ratio']:.1f}%)",
           title="PCA-проєкція за сортами (візуальна перевірка)")
    ax.legend()
    finish(fig, output, "pca_true_cultivars.png", show)


def plot_stability(runs, output, show=False):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    for variant, group in runs.groupby("variant", sort=False):
        label = "Стандартизовані" if variant == "scaled" else "Без масштабування"
        x = np.arange(len(group))
        axes[0].plot(x, group["silhouette"], "o-", label=label)
        axes[1].plot(x, group["ARI_vs_cultivar"], "o-", label=label)
    ticks = runs.loc[runs["variant"] == "scaled", "seed"].tolist()
    for ax, name in zip(axes, ["Silhouette", "ARI відносно сортів"]):
        ax.set(xticks=np.arange(len(ticks)), xticklabels=ticks, xlabel="Random seed",
               ylabel=name)
        ax.legend(fontsize=8, loc="best")
    finish(fig, output, "stability.png", show)


def plot_profiles(X_scaled, labels, output, show=False):
    profiles = X_scaled.groupby(labels).mean()
    fig, ax = plt.subplots(figsize=(11, 3.4), layout="constrained")
    sns.heatmap(profiles, cmap="vlag", center=0, annot=True, fmt=".1f", ax=ax,
                cbar_kws={"label": "Середнє стандартизоване значення"})
    ax.set(ylabel="Кластер", xlabel="")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right")
    finish(fig, output, "cluster_profiles.png", show)
