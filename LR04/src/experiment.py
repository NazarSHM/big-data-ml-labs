"""Reproducible Wine clustering experiment."""
# %% imports
from itertools import combinations
from pathlib import Path
import json
import platform

import numpy as np
import pandas as pd
import sklearn
import scipy
import matplotlib
import seaborn as sns
import joblib
import threadpoolctl
from sklearn.cluster import KMeans
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score, silhouette_samples
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

# %% configuration
SEED = 42
SEEDS = (42, 0, 1, 7, 21)
K_VALUES = range(2, 9)
N_INIT = 10
BASELINE_K = 2
VARIANCE_THRESHOLD = 0.90
MIN_SILHOUETTE = 0.25
MAX_SILHOUETTE_RANGE = 0.03
MIN_STABILITY_ARI = 0.90
MIN_DOMAIN_ARI = 0.75
MIN_ARI_GAIN = 0.20


# %% dataset
def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Keep the original labels separate from the features."""
    wine = load_wine(as_frame=True)
    X = wine.data.copy()
    X.index.name = "sample_id"
    X.columns.name = "feature"
    y_true = wine.target.rename("cultivar").copy()
    y_true.index.name = "sample_id"
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Non-finite feature values.")
    return X, y_true


def scale_features(X: pd.DataFrame) -> pd.DataFrame:
    """Scale all observations; this is exploratory clustering, not prediction."""
    scaler = StandardScaler()
    return pd.DataFrame(scaler.fit_transform(X), index=X.index, columns=X.columns)


def iqr_flags(X: pd.DataFrame) -> pd.DataFrame:
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    return X.lt(q1 - 1.5 * iqr) | X.gt(q3 + 1.5 * iqr)


def scaling_statistics(X: pd.DataFrame, X_scaled: pd.DataFrame) -> pd.DataFrame:
    raw_var = X.var(ddof=0)
    return pd.DataFrame({
        "raw_mean": X.mean(), "raw_std": X.std(ddof=0),
        "raw_variance_share": raw_var / raw_var.sum(),
        "scaled_mean": X_scaled.mean(), "scaled_std": X_scaled.std(ddof=0),
    })


# %% pca
def analyze_pca(X_scaled: pd.DataFrame):
    """Fit full PCA and a separate two-component projection."""
    with threadpool_limits(limits=1):
        pca = PCA(svd_solver="full").fit(X_scaled)
        pca2 = PCA(n_components=2, svd_solver="full").fit(X_scaled)
        projection = pca2.transform(X_scaled)
    ratio = pca.explained_variance_ratio_
    variance = pd.DataFrame({
        "component": np.arange(1, len(ratio) + 1),
        "explained_variance_ratio": ratio,
        "cumulative_variance": np.cumsum(ratio),
    })
    n90 = int(np.searchsorted(variance["cumulative_variance"], VARIANCE_THRESHOLD) + 1)
    scores = pd.DataFrame(projection, index=X_scaled.index, columns=["PC1", "PC2"])
    loadings = pd.DataFrame(
        pca2.components_.T, index=X_scaled.columns, columns=["PC1", "PC2"]
    )
    return variance, n90, scores, loadings


# %% clustering
def fit_kmeans(X: pd.DataFrame, k: int, seed: int = SEED) -> KMeans:
    """Do not accept class labels; all fits use the same restart count."""
    with threadpool_limits(limits=1):
        return KMeans(n_clusters=k, n_init=N_INIT, random_state=seed,
                      init="k-means++", algorithm="lloyd").fit(X)


def silhouette(X: pd.DataFrame, labels: np.ndarray) -> float:
    with threadpool_limits(limits=1):
        return float(silhouette_score(X, labels))


def scan_k(X_scaled: pd.DataFrame) -> pd.DataFrame:
    records = []
    for k in K_VALUES:
        model = fit_kmeans(X_scaled, k)
        records.append({"k": k, "inertia": model.inertia_,
                        "silhouette": silhouette(X_scaled, model.labels_)})
    return pd.DataFrame(records)


def choose_k(scan: pd.DataFrame) -> int:
    return int(scan.sort_values(["silhouette", "k"], ascending=[False, True])
               .iloc[0]["k"])


def elbow_candidate(scan: pd.DataFrame) -> int:
    """Diagnostic: largest distance below a line between normalized endpoints."""
    k = scan["k"].to_numpy(dtype=float)
    inertia = scan["inertia"].to_numpy(dtype=float)
    x = (k - k[0]) / (k[-1] - k[0])
    drop = inertia[0] - inertia[-1]
    if drop <= 0:
        return int(k[0])
    y = (inertia - inertia[-1]) / drop
    return int(k[np.argmax((1 - x) - y)])


# %% evaluation
def cluster_sizes(labels: np.ndarray, k: int) -> str:
    return "; ".join(f"{i}: {n}" for i, n in enumerate(np.bincount(labels, minlength=k)))


def evaluate_model(X: pd.DataFrame, X_scaled: pd.DataFrame,
                   y_true: pd.Series, model: KMeans, variant: str) -> dict:
    labels = model.labels_
    return {
        "variant": variant, "k": model.n_clusters,
        "silhouette": silhouette(X, labels),
        "silhouette_in_scaled_space": silhouette(X_scaled, labels),
        "ARI": float(adjusted_rand_score(y_true, labels)),
        "cluster_sizes": cluster_sizes(labels, model.n_clusters),
    }


def stability_analysis(X: pd.DataFrame, y_true: pd.Series, k: int, variant: str):
    """ARI between partitions is invariant to permutation of cluster IDs."""
    records, partitions = [], {}
    for seed in SEEDS:
        model = fit_kmeans(X, k, seed)
        labels = model.labels_
        partitions[seed] = labels
        records.append({
            "variant": variant, "seed": seed,
            "silhouette": silhouette(X, labels),
            "ARI_vs_cultivar": float(adjusted_rand_score(y_true, labels)),
            "inertia": model.inertia_,
            "cluster_sizes": cluster_sizes(labels, k),
        })
    pairs = [
        {"variant": variant, "seed_a": a, "seed_b": b,
         "partition_ARI": float(adjusted_rand_score(partitions[a], partitions[b]))}
        for a, b in combinations(SEEDS, 2)
    ]
    return pd.DataFrame(records), pd.DataFrame(pairs)


def summarize_stability(runs: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    records = []
    for variant, group in runs.groupby("variant", sort=False):
        between = pairs.loc[pairs["variant"] == variant, "partition_ARI"]
        record = {"variant": variant, "min_partition_ARI": between.min(),
                  "mean_partition_ARI": between.mean()}
        for name in ("silhouette", "ARI_vs_cultivar"):
            values = group[name]
            record.update({f"{name}_mean": values.mean(),
                           f"{name}_std": values.std(ddof=1),
                           f"{name}_min": values.min(),
                           f"{name}_max": values.max(),
                           f"{name}_range": values.max() - values.min()})
        records.append(record)
    return pd.DataFrame(records)


def check_plan(metrics: pd.DataFrame, scan: pd.DataFrame,
               stability: pd.DataFrame) -> dict:
    values = metrics.set_index("variant")
    scaled = values.loc["scaled"]
    raw = values.loc["raw"]
    stable = stability.set_index("variant").loc["scaled"]
    baseline = scan.loc[scan["k"] == BASELINE_K, "silhouette"].item()
    checks = {
        "silhouette_threshold": bool(scaled["silhouette"] >= MIN_SILHOUETTE),
        "not_below_baseline": bool(scaled["silhouette"] >= baseline - 1e-12),
        "silhouette_range": bool(stable["silhouette_range"] <= MAX_SILHOUETTE_RANGE),
        "partition_stability": bool(stable["min_partition_ARI"] >= MIN_STABILITY_ARI),
        "domain_agreement": bool(scaled["ARI"] >= MIN_DOMAIN_ARI),
        "scaling_hypothesis": bool(scaled["ARI"] - raw["ARI"] >= MIN_ARI_GAIN),
    }
    checks["structure_accepted"] = all(checks[key] for key in (
        "silhouette_threshold", "not_below_baseline", "silhouette_range",
        "partition_stability",
    ))
    return checks


# %% diagnostics
def cluster_diagnostics(X: pd.DataFrame, X_scaled: pd.DataFrame,
                        model: KMeans) -> pd.DataFrame:
    """Flag observations, not automatically remove them."""
    labels = model.labels_
    with threadpool_limits(limits=1):
        distances = model.transform(X_scaled)[np.arange(len(X)), labels]
        sample_scores = silhouette_samples(X_scaled, labels)
    flags = iqr_flags(X)
    result = pd.DataFrame({
        "cluster": labels, "silhouette": sample_scores,
        "distance_to_centroid": distances, "iqr_feature_count": flags.sum(axis=1),
        "iqr_features": flags.apply(lambda row: ", ".join(row.index[row]), axis=1),
    }, index=X.index)
    grouped = result.groupby("cluster")["distance_to_centroid"]
    q1 = grouped.transform("quantile", q=0.25)
    q3 = grouped.transform("quantile", q=0.75)
    result["far_from_centroid"] = result["distance_to_centroid"] > q3 + 1.5 * (q3 - q1)
    result["negative_silhouette"] = result["silhouette"] < 0
    return result


# %% export
def export_results(output: Path, X: pd.DataFrame, X_scaled: pd.DataFrame,
                   y_true: pd.Series, variance: pd.DataFrame, n90: int,
                   scores: pd.DataFrame, loadings: pd.DataFrame,
                   scan: pd.DataFrame, models: dict, metrics: pd.DataFrame,
                   runs: pd.DataFrame, pairs: pd.DataFrame, stability: pd.DataFrame,
                   diagnostics: pd.DataFrame, checks: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    scaled_model = models["scaled"]
    assignments = scores.assign(cultivar=y_true, cluster_scaled=scaled_model.labels_,
                                cluster_raw=models["raw"].labels_)
    tables = {
        "data_preview": X.head(), "descriptive_statistics": X.describe().T,
        "missing_values": X.isna().sum().rename("missing").to_frame(),
        "scaling_statistics": scaling_statistics(X, X_scaled),
        "iqr_outlier_counts": iqr_flags(X).sum().rename("count").to_frame(),
        "pca_variance": variance, "pca_loadings": loadings,
        "k_selection": scan, "model_metrics": metrics,
        "stability_runs": runs, "stability_pairs": pairs, "stability_summary": stability,
        "cluster_assignments": assignments, "cluster_diagnostics": diagnostics,
        "cluster_profiles": X.groupby(scaled_model.labels_).mean().rename_axis("cluster"),
        "cluster_profiles_scaled": X_scaled.groupby(scaled_model.labels_).mean().rename_axis("cluster"),
        "cultivar_cluster_scaled": pd.crosstab(y_true, scaled_model.labels_,
                                               colnames=["cluster"]),
        "cultivar_cluster_raw": pd.crosstab(y_true, models["raw"].labels_,
                                            colnames=["cluster"]),
    }
    no_index = {"pca_variance", "k_selection", "model_metrics", "stability_runs",
                "stability_pairs", "stability_summary"}
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=name not in no_index,
                     float_format="%.10g")
    metadata = {
        "dataset": "Wine (scikit-learn)", "n_samples": len(X),
        "n_features": X.shape[1], "feature_names": X.columns.tolist(),
        "missing_values": int(X.isna().sum().sum()), "duplicate_rows": int(X.duplicated().sum()),
        "random_state": SEED, "stability_seeds": list(SEEDS), "n_init": N_INIT,
        "kmeans_init": "k-means++", "kmeans_algorithm": "lloyd",
        "k_values": list(K_VALUES), "baseline_k": BASELINE_K,
        "selected_k": int(scaled_model.n_clusters), "elbow_candidate": elbow_candidate(scan),
        "pca_solver": "full", "components_for_90_percent": n90,
        "pca_2d_variance": float(variance.loc[1, "cumulative_variance"]),
        "plan_thresholds": {
            "min_silhouette": MIN_SILHOUETTE, "max_silhouette_range": MAX_SILHOUETTE_RANGE,
            "min_stability_ARI": MIN_STABILITY_ARI, "min_domain_ARI": MIN_DOMAIN_ARI,
            "min_domain_ARI_gain": MIN_ARI_GAIN,
        },
        "plan_checks": checks,
        "versions": {
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__, "seaborn": sns.__version__,
            "joblib": joblib.__version__, "threadpoolctl": threadpoolctl.__version__,
        },
    }
    (output / "experiment_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
