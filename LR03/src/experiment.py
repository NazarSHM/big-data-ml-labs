"""Reproducible classification experiment on Wisconsin Breast Cancer."""

# %% imports
from dataclasses import dataclass
from pathlib import Path
import json
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, clone
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    make_scorer, precision_score, recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold, cross_validate, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42
TEST_SIZE = 0.2
LABELS = [0, 1]
CLASS_NAMES = ["benign (0)", "malignant (1)"]
METRIC_NAMES = ["Accuracy", "Precision", "Recall", "F1"]


# %% dataset
def load_dataset() -> pd.DataFrame:
    """Load numeric features and encode malignant as the positive class."""
    data = load_breast_cancer()
    if list(data.target_names) != ["malignant", "benign"]:
        raise ValueError("Unexpected source class mapping.")

    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = (data.target == 0).astype(int)

    if df.isna().any().any() or not np.isfinite(df.to_numpy()).all():
        raise ValueError("Dataset contains missing or non-finite values.")
    if set(df["target"]) != set(LABELS):
        raise ValueError("Both classes are required.")
    return df


def class_balance(y: pd.Series) -> pd.DataFrame:
    counts = y.value_counts().reindex(LABELS, fill_value=0)
    return pd.DataFrame({
        "class": CLASS_NAMES,
        "count": counts,
        "share": counts / len(y),
    }).rename_axis("target")


def save_eda(df: pd.DataFrame, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    df.head().to_csv(output / "data_preview.csv", index=False)
    df.describe().T.to_csv(output / "descriptive_statistics.csv")
    df.isna().sum().rename("missing").to_csv(output / "missing_values.csv")
    class_balance(df["target"]).to_csv(output / "class_balance.csv")


# %% preparation
@dataclass
class DataSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    X_train_scaled: np.ndarray
    X_test_scaled: np.ndarray
    scaler: StandardScaler


def prepare_data(df: pd.DataFrame) -> DataSplit:
    X = df.drop(columns="target")
    y = df["target"]
    # Preserve the exact split prescribed in the laboratory instructions.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return DataSplit(
        X_train, X_test, y_train, y_test,
        X_train_scaled, X_test_scaled, scaler,
    )


def split_balance(split: DataSplit) -> pd.DataFrame:
    return pd.DataFrame({
        "train": split.y_train.value_counts().reindex(LABELS, fill_value=0),
        "test": split.y_test.value_counts().reindex(LABELS, fill_value=0),
    }).rename_axis("target")


def scaling_statistics(split: DataSplit) -> pd.DataFrame:
    return pd.DataFrame({
        "train_mean_before": split.X_train.mean(),
        "train_std_before": split.X_train.std(ddof=0),
        "train_mean_after": split.X_train_scaled.mean(axis=0),
        "train_std_after": split.X_train_scaled.std(axis=0),
        "test_mean_after": split.X_test_scaled.mean(axis=0),
        "test_std_after": split.X_test_scaled.std(axis=0),
    })


# %% models
@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: BaseEstimator
    scaled: bool


def model_specs() -> tuple[ModelSpec, ...]:
    return (
        ModelSpec("LR", LogisticRegression(), True),
        ModelSpec("SVM-linear", SVC(kernel="linear"), True),
        ModelSpec("SVM-rbf", SVC(kernel="rbf"), True),
        ModelSpec("RF", RandomForestClassifier(random_state=SEED), False),
    )


def calculate_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=LABELS
    ).ravel()
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, pos_label=1,
                                     zero_division=0),
        "Recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "F1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


@dataclass
class Evaluation:
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    matrices: dict[str, np.ndarray]
    reports: dict[str, str]


def evaluate_models(split: DataSplit) -> Evaluation:
    """Fit on train and evaluate each fixed configuration on the same test."""
    rows = []
    predictions = pd.DataFrame({"actual": split.y_test})
    matrices = {}
    reports = {}

    for spec in model_specs():
        train = split.X_train_scaled if spec.scaled else split.X_train
        test = split.X_test_scaled if spec.scaled else split.X_test

        model = clone(spec.estimator)
        model.fit(train, split.y_train)
        pred = model.predict(test)
        predictions[spec.name] = pred
        rows.append({"Model": spec.name,
                     **calculate_metrics(split.y_test, pred)})
        matrices[spec.name] = confusion_matrix(
            split.y_test, pred, labels=LABELS
        )
        reports[spec.name] = classification_report(
            split.y_test, pred, labels=LABELS, target_names=CLASS_NAMES,
            digits=4, zero_division=0,
        )

    metrics = pd.DataFrame(rows).set_index("Model")
    return Evaluation(metrics, predictions, matrices, reports)


# %% validation
def cv_estimator(spec: ModelSpec) -> BaseEstimator:
    """Fit a fresh scaler inside every training fold when required."""
    if spec.scaled:
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", clone(spec.estimator)),
        ])
    return clone(spec.estimator)


def training_cross_validation(split: DataSplit) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Additional five-fold assessment of fixed configurations on train only."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {
        "Accuracy": "accuracy",
        "Precision": make_scorer(precision_score, pos_label=1,
                                zero_division=0),
        "Recall": make_scorer(recall_score, pos_label=1, zero_division=0),
        "F1": make_scorer(f1_score, pos_label=1, zero_division=0),
    }

    rows = []
    for spec in model_specs():
        scores = cross_validate(
            cv_estimator(spec), split.X_train, split.y_train,
            cv=cv, scoring=scoring, error_score="raise",
        )
        for fold in range(cv.get_n_splits()):
            rows.append({
                "Model": spec.name,
                "Fold": fold + 1,
                **{name: scores[f"test_{name}"][fold] for name in METRIC_NAMES},
            })

    folds = pd.DataFrame(rows)
    summary = folds.groupby("Model", sort=False)[METRIC_NAMES].agg(
        ["mean", "std"]
    )
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return folds, summary


# %% export
def export_results(
    split: DataSplit,
    evaluation: Evaluation,
    folds: pd.DataFrame,
    cv_summary: pd.DataFrame,
    output: Path,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    split_balance(split).to_csv(output / "split_balance.csv")
    scaling_statistics(split).to_csv(
        output / "scaling_statistics.csv", float_format="%.8f"
    )
    evaluation.metrics.to_csv(output / "model_metrics.csv", float_format="%.8f")
    evaluation.predictions.sort_index().to_csv(
        output / "test_predictions.csv", index_label="record_index"
    )
    (output / "classification_reports.txt").write_text(
        "\n".join(f"{name}\n{report}" for name, report in
                  evaluation.reports.items()),
        encoding="utf-8",
    )
    folds.to_csv(output / "cv_folds.csv", index=False, float_format="%.8f")
    cv_summary.to_csv(output / "cv_summary.csv", float_format="%.8f")
    metadata = {
        "dataset": "Wisconsin Breast Cancer (scikit-learn)",
        "target_mapping": {"0": "benign", "1": "malignant"},
        "positive_class": 1,
        "random_state": SEED,
        "test_size": TEST_SIZE,
        "train_size": len(split.y_train),
        "test_size_records": len(split.y_test),
        "features": list(split.X_train.columns),
        "cv_folds": 5,
        "cv_scope": "training data only",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "models": {
            spec.name: {
                "parameters": spec.estimator.get_params(),
                "standard_scaler": spec.scaled,
            }
            for spec in model_specs()
        },
    }
    (output / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
