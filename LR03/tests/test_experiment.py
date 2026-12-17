"""Regression and invariants for the laboratory experiment."""

import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.pipeline import Pipeline

from src.experiment import (
    METRIC_NAMES, calculate_metrics, class_balance, cv_estimator,
    evaluate_models, export_results, load_dataset, model_specs,
    prepare_data, save_eda, scaling_statistics, training_cross_validation,
)


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_dataset()
        cls.split = prepare_data(cls.df)
        cls.result = evaluate_models(cls.split)
        cls.folds, cls.summary = training_cross_validation(cls.split)

    def test_dataset_schema(self):
        self.assertEqual(self.df.shape, (569, 31))
        self.assertEqual(self.df.columns[-1], "target")
        self.assertFalse(self.df.isna().any().any())
        self.assertTrue(np.isfinite(self.df.to_numpy()).all())

    def test_target_mapping(self):
        data = load_breast_cancer()
        np.testing.assert_array_equal(self.df.target, data.target == 0)
        self.assertEqual(class_balance(self.df.target)["count"].to_dict(),
                         {0: 357, 1: 212})

    def test_split_is_disjoint_complete_and_reproducible(self):
        split = self.split
        self.assertEqual(split.X_train.shape, (455, 30))
        self.assertEqual(split.X_test.shape, (114, 30))
        self.assertTrue(set(split.X_train.index).isdisjoint(split.X_test.index))
        self.assertEqual(set(split.X_train.index) | set(split.X_test.index),
                         set(self.df.index))
        self.assertTrue(split.X_train.index.equals(split.y_train.index))
        self.assertTrue(split.X_test.index.equals(split.y_test.index))
        again = prepare_data(self.df)
        pd.testing.assert_frame_equal(split.X_train, again.X_train)
        pd.testing.assert_frame_equal(split.X_test, again.X_test)

    def test_split_class_counts(self):
        self.assertEqual(self.split.y_train.value_counts().to_dict(),
                         {0: 286, 1: 169})
        self.assertEqual(self.split.y_test.value_counts().to_dict(),
                         {0: 71, 1: 43})

    def test_scaler_fitted_only_on_train(self):
        s = self.split
        self.assertEqual(s.scaler.n_samples_seen_, len(s.X_train))
        np.testing.assert_allclose(s.scaler.mean_, s.X_train.mean())
        np.testing.assert_allclose(s.scaler.var_, s.X_train.var(ddof=0))
        np.testing.assert_allclose(s.X_train_scaled.mean(axis=0), 0,
                                   atol=1e-10)
        np.testing.assert_allclose(s.X_train_scaled.std(axis=0), 1)
        np.testing.assert_allclose(s.X_test_scaled, s.scaler.transform(s.X_test))
        self.assertFalse(np.allclose(s.scaler.mean_, self.df.drop(
            columns="target").mean()))

    def test_scaling_statistics_match_features(self):
        stats = scaling_statistics(self.split)
        self.assertEqual(list(stats.index), list(self.split.X_train.columns))
        np.testing.assert_allclose(stats.train_std_after, 1)

    def test_prescribed_configurations(self):
        specs = model_specs()
        self.assertEqual([s.name for s in specs],
                         ["LR", "SVM-linear", "SVM-rbf", "RF"])
        self.assertEqual([s.scaled for s in specs], [True, True, True, False])
        self.assertEqual(specs[1].estimator.kernel, "linear")
        self.assertEqual(specs[2].estimator.kernel, "rbf")
        self.assertEqual(specs[3].estimator.random_state, 42)

    def test_predictions_and_confusion_matrix(self):
        result = self.result
        self.assertTrue(result.predictions.index.equals(self.split.y_test.index))
        for name, row in result.metrics.iterrows():
            self.assertTrue(set(result.predictions[name]).issubset({0, 1}))
            np.testing.assert_array_equal(
                result.matrices[name], [[row.TN, row.FP], [row.FN, row.TP]]
            )
            self.assertEqual(row.TN + row.FP + row.FN + row.TP, 114)
            self.assertEqual(row.TP + row.FN, 43)
            self.assertEqual(row.TN + row.FP, 71)
            self.assertIn("malignant (1)", result.reports[name])

    def test_metrics_independent_calculation(self):
        for name, row in self.result.metrics.iterrows():
            with self.subTest(model=name):
                self.assertAlmostEqual(row.Accuracy, (row.TN + row.TP) / 114)
                self.assertAlmostEqual(row.Precision, row.TP / (row.TP + row.FP))
                self.assertAlmostEqual(row.Recall, row.TP / (row.TP + row.FN))
                self.assertAlmostEqual(
                    row.F1, 2 * row.TP / (2 * row.TP + row.FN + row.FP)
                )

    def test_no_positive_predictions(self):
        metrics = calculate_metrics(pd.Series([0, 1, 1]), np.zeros(3, dtype=int))
        self.assertEqual(metrics["TN"], 1)
        self.assertEqual(metrics["FN"], 2)
        for key in ["Precision", "Recall", "F1"]:
            self.assertEqual(metrics[key], 0.0)

    def test_reference_predictions(self):
        # Expected values for the fixed split and pinned package versions.
        expected = [[70, 1, 2, 41], [68, 3, 2, 41],
                    [71, 0, 2, 41], [70, 1, 3, 40]]
        np.testing.assert_array_equal(
            self.result.metrics[["TN", "FP", "FN", "TP"]], expected
        )

    def test_cv_pipelines(self):
        for spec in model_specs():
            estimator = cv_estimator(spec)
            if spec.scaled:
                self.assertIsInstance(estimator, Pipeline)
                self.assertNotEqual(id(estimator["model"]), id(spec.estimator))
                self.assertFalse(hasattr(estimator["scaler"], "mean_"))
            else:
                self.assertNotIsInstance(estimator, Pipeline)

    def test_cv_summary(self):
        self.assertEqual(len(self.folds), 20)
        counts = self.folds.groupby("Model")["Fold"].nunique()
        self.assertTrue((counts == 5).all())
        for name, group in self.folds.groupby("Model"):
            for metric in METRIC_NAMES:
                self.assertTrue(group[metric].between(0, 1).all())
                self.assertAlmostEqual(self.summary.loc[name, f"{metric}_mean"],
                                       group[metric].mean())
                self.assertAlmostEqual(self.summary.loc[name, f"{metric}_std"],
                                       group[metric].std())

    def test_export_roundtrip(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            save_eda(self.df, output)
            export_results(self.split, self.result, self.folds, self.summary, output)
            metrics = pd.read_csv(output / "model_metrics.csv", index_col="Model")
            pd.testing.assert_frame_equal(metrics, self.result.metrics,
                                          check_exact=False, atol=1e-8)
            predictions = pd.read_csv(output / "test_predictions.csv", index_col=0)
            pd.testing.assert_frame_equal(
                predictions, self.result.predictions.sort_index(),
                check_names=False,
            )
            metadata = json.loads((output / "experiment_metadata.json").read_text())
            self.assertEqual(metadata["positive_class"], 1)
            self.assertEqual(metadata["cv_scope"], "training data only")


if __name__ == "__main__":
    unittest.main()
