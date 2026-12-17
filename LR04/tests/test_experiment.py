"""Checks of the protocol and numerical invariants."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from src.experiment import (
    BASELINE_K, K_VALUES, N_INIT, SEEDS, SEED, load_dataset, scale_features,
    iqr_flags, scaling_statistics, analyze_pca, scan_k, choose_k, elbow_candidate,
    fit_kmeans, evaluate_model, stability_analysis, summarize_stability,
    cluster_diagnostics, check_plan, export_results,
)


class WineExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = load_dataset()
        cls.scaled = scale_features(cls.X)
        cls.variance, cls.n90, cls.scores, cls.loadings = analyze_pca(cls.scaled)
        cls.scan = scan_k(cls.scaled)
        cls.k = choose_k(cls.scan)
        cls.spaces = {"scaled": cls.scaled, "raw": cls.X}
        cls.models = {name: fit_kmeans(space, cls.k)
                      for name, space in cls.spaces.items()}
        cls.metrics = pd.DataFrame([
            evaluate_model(space, cls.scaled, cls.y, cls.models[name], name)
            for name, space in cls.spaces.items()
        ])
        result = [stability_analysis(space, cls.y, cls.k, name)
                  for name, space in cls.spaces.items()]
        cls.runs = pd.concat([r[0] for r in result], ignore_index=True)
        cls.pairs = pd.concat([r[1] for r in result], ignore_index=True)
        cls.summary = summarize_stability(cls.runs, cls.pairs)
        cls.diagnostics = cluster_diagnostics(cls.X, cls.scaled, cls.models["scaled"])
        cls.checks = check_plan(cls.metrics, cls.scan, cls.summary)

    def test_dataset_shape_and_labels(self):
        self.assertEqual(self.X.shape, (178, 13))
        self.assertEqual(len(self.y), len(self.X))
        self.assertEqual(set(self.y), {0, 1, 2})
        self.assertNotIn("target", self.X.columns)
        self.assertNotIn("cultivar", self.X.columns)
        self.assertTrue(np.isfinite(self.X.to_numpy()).all())

    def test_scaling_means_and_variances(self):
        np.testing.assert_allclose(self.scaled.mean(), 0, atol=1e-12)
        np.testing.assert_allclose(self.scaled.std(ddof=0), 1, atol=1e-12)
        self.assertEqual(self.X.columns.tolist(), self.scaled.columns.tolist())
        self.assertGreater(self.X["proline"].std(), 100)

    def test_variance_shares(self):
        stats = scaling_statistics(self.X, self.scaled)
        self.assertAlmostEqual(stats["raw_variance_share"].sum(), 1)
        self.assertGreater(stats.loc["proline", "raw_variance_share"], .95)

    def test_iqr_rule(self):
        data = pd.DataFrame({"x": [0, 1, 2, 3, 100]})
        self.assertEqual(iqr_flags(data)["x"].tolist(), [False, False, False, False, True])

    def test_pca_variances(self):
        ratio = self.variance["explained_variance_ratio"]
        self.assertEqual(len(ratio), 13)
        self.assertAlmostEqual(ratio.sum(), 1.0)
        self.assertTrue((ratio >= 0).all())
        self.assertTrue((np.diff(ratio) <= 1e-12).all())

    def test_pca_minimum_components(self):
        cumulative = self.variance["cumulative_variance"]
        self.assertGreaterEqual(cumulative.iloc[self.n90 - 1], .9)
        self.assertLess(cumulative.iloc[self.n90 - 2], .9)

    def test_projection_and_orthogonality(self):
        self.assertEqual(self.scores.shape, (178, 2))
        np.testing.assert_allclose(self.loadings.T @ self.loadings, np.eye(2), atol=1e-12)

    def test_k_search(self):
        self.assertEqual(self.scan["k"].tolist(), list(K_VALUES))
        self.assertTrue(self.scan["silhouette"].between(-1, 1).all())
        self.assertTrue((self.scan["inertia"] >= 0).all())
        self.assertIn(elbow_candidate(self.scan), K_VALUES)

    def test_selection_rule(self):
        self.assertEqual(self.k, self.scan.loc[self.scan["silhouette"].idxmax(), "k"])
        self.assertGreaterEqual(self.scan["silhouette"].max(),
                                self.scan.loc[self.scan["k"] == BASELINE_K, "silhouette"].item())
        tie = pd.DataFrame({"k": [4, 3, 2], "silhouette": [.4, .4, .3]})
        self.assertEqual(choose_k(tie), 3)

    def test_model_configuration_and_cluster_sizes(self):
        for model in self.models.values():
            self.assertEqual(model.n_init, N_INIT)
            self.assertEqual(model.init, "k-means++")
            self.assertEqual(model.algorithm, "lloyd")
            self.assertEqual(model.random_state, SEED)
            self.assertEqual(model.n_clusters, self.k)
            self.assertEqual(model.cluster_centers_.shape, (self.k, 13))
            self.assertEqual(np.bincount(model.labels_).sum(), 178)
            self.assertEqual(len(np.unique(model.labels_)), self.k)

    def test_ari_invariant_to_label_permutation(self):
        labels = self.models["scaled"].labels_
        self.assertAlmostEqual(adjusted_rand_score(labels, self.k - 1 - labels), 1)

    def test_reproducibility(self):
        repeat = fit_kmeans(self.scaled, self.k)
        self.assertAlmostEqual(adjusted_rand_score(repeat.labels_, self.models["scaled"].labels_), 1)

    def test_metrics_and_common_space(self):
        self.assertEqual(set(self.metrics["variant"]), {"scaled", "raw"})
        self.assertTrue(self.metrics["ARI"].between(-1, 1).all())
        self.assertTrue(self.metrics["silhouette"].between(-1, 1).all())
        scaled = self.metrics.set_index("variant").loc["scaled"]
        self.assertAlmostEqual(scaled["silhouette"], scaled["silhouette_in_scaled_space"])

    def test_stability_seed_count_and_pairs(self):
        for variant in self.spaces:
            runs = self.runs.loc[self.runs["variant"] == variant]
            pairs = self.pairs.loc[self.pairs["variant"] == variant]
            self.assertEqual(runs["seed"].tolist(), list(SEEDS))
            self.assertEqual(len(pairs), 10)
            self.assertTrue(pairs["partition_ARI"].between(-1, 1).all())

    def test_stability_summary(self):
        for _, row in self.summary.iterrows():
            runs = self.runs.loc[self.runs["variant"] == row["variant"]]
            self.assertAlmostEqual(row["silhouette_range"], runs["silhouette"].max() - runs["silhouette"].min())
            self.assertAlmostEqual(row["ARI_vs_cultivar_std"], runs["ARI_vs_cultivar"].std(ddof=1))

    def test_diagnostics(self):
        self.assertEqual(len(self.diagnostics), 178)
        self.assertTrue((self.diagnostics["distance_to_centroid"] >= 0).all())
        self.assertTrue(self.diagnostics["silhouette"].between(-1, 1).all())
        np.testing.assert_array_equal(
            self.diagnostics["negative_silhouette"], self.diagnostics["silhouette"] < 0
        )
        self.assertAlmostEqual(self.diagnostics["silhouette"].mean(),
                               self.metrics.set_index("variant").loc["scaled", "silhouette"])

    def test_acceptance_rejects_unstable_partition(self):
        unstable = self.summary.copy()
        unstable.loc[unstable["variant"] == "scaled", "min_partition_ARI"] = 0.1
        self.assertFalse(check_plan(self.metrics, self.scan, unstable)["structure_accepted"])

    def test_exports(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            export_results(out, self.X, self.scaled, self.y, self.variance,
                           self.n90, self.scores, self.loadings, self.scan, self.models,
                           self.metrics, self.runs, self.pairs, self.summary,
                           self.diagnostics, self.checks)
            assignments = pd.read_csv(out / "cluster_assignments.csv")
            self.assertEqual(len(assignments), 178)
            self.assertTrue((out / "experiment_metadata.json").is_file())
            self.assertEqual(len(pd.read_csv(out / "stability_runs.csv")), 10)


if __name__ == "__main__":
    unittest.main()
