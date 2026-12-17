"""Run LR04 from the command line."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd

from src.experiment import (
    load_dataset, scale_features, scaling_statistics, iqr_flags, analyze_pca,
    scan_k, choose_k, elbow_candidate, fit_kmeans, evaluate_model,
    stability_analysis, summarize_stability, check_plan,
    cluster_diagnostics, export_results,
)
from src.visualization import (
    plot_eda, plot_pca_variance, plot_true_projection, plot_k_selection,
    plot_pca_projection, plot_stability, plot_profiles,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "results")
    output = parser.parse_args().output
    X, y_true = load_dataset()
    print(f"Wine: {X.shape[0]} samples, {X.shape[1]} features")
    print(X.describe().T.to_string())
    print(f"Missing values: {X.isna().sum().sum()}, duplicates: {X.duplicated().sum()}")
    print("IQR feature counts:\n", iqr_flags(X).sum().to_string())

    X_scaled = scale_features(X)
    print("\nScaling statistics:\n", scaling_statistics(X, X_scaled).round(5).to_string())
    plot_eda(X, X_scaled, output)

    variance, n90, scores, loadings = analyze_pca(X_scaled)
    print("\nPCA:\n", variance.round(4).to_string(index=False))
    print(f"Components for >=90%: {n90}; PC1+PC2: {variance.iloc[1]['cumulative_variance']:.2%}")
    plot_pca_variance(variance, n90, output)
    # This visualization is not used in the automated choice of k.
    plot_true_projection(scores, variance, y_true, output)

    scan = scan_k(X_scaled)
    k = choose_k(scan)
    elbow = elbow_candidate(scan)
    print("\nK selection:\n", scan.round(4).to_string(index=False))
    print(f"Selected k={k}; elbow candidate={elbow}")
    plot_k_selection(scan, k, elbow, output)

    spaces = {"scaled": X_scaled, "raw": X}
    models = {variant: fit_kmeans(space, k) for variant, space in spaces.items()}
    metrics = pd.DataFrame([
        evaluate_model(space, X_scaled, y_true, models[variant], variant)
        for variant, space in spaces.items()
    ])
    results = [stability_analysis(space, y_true, k, variant)
               for variant, space in spaces.items()]
    runs = pd.concat([r[0] for r in results], ignore_index=True)
    pairs = pd.concat([r[1] for r in results], ignore_index=True)
    stability = summarize_stability(runs, pairs)
    diagnostics = cluster_diagnostics(X, X_scaled, models["scaled"])
    checks = check_plan(metrics, scan, stability)

    print("\nFinal metrics:\n", metrics.round(4).to_string(index=False))
    print("\nStability (5 seeds per variant):\n", runs.round(4).to_string(index=False))
    print("\nStability summary:\n", stability.round(4).to_string(index=False))
    print("\nPlan checks:", checks)
    print("Potential outliers:", int((diagnostics["iqr_feature_count"] > 0).sum()))
    print("Negative silhouettes:", diagnostics.index[diagnostics["negative_silhouette"]].tolist())
    print("Far from centroid:", diagnostics.index[diagnostics["far_from_centroid"]].tolist())
    print("Cultivar/cluster:\n", pd.crosstab(y_true, models["scaled"].labels_))

    plot_pca_projection(scores, variance, y_true, models, output)
    plot_stability(runs, output)
    plot_profiles(X_scaled, models["scaled"].labels_, output)
    export_results(output, X, X_scaled, y_true, variance, n90, scores,
                   loadings, scan, models, metrics, runs, pairs, stability,
                   diagnostics, checks)
    print(f"\nResults: {output.resolve()}")


if __name__ == "__main__":
    main()
