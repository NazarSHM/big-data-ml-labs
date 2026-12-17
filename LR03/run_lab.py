"""Run all LR03 calculations and save results without Jupyter."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from src.experiment import (
    METRIC_NAMES, class_balance, evaluate_models, export_results, load_dataset,
    prepare_data, save_eda, scaling_statistics, split_balance,
    training_cross_validation,
)
from src.visualization import plot_cv, plot_eda, plot_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "results")
    output = parser.parse_args().output

    df = load_dataset()
    print(df.head().to_string())
    df.info()
    print(df.describe().T.to_string())
    print(class_balance(df["target"]).to_string())
    save_eda(df, output)
    plot_eda(df, output)

    split = prepare_data(df)
    print(split_balance(split).to_string())
    print(scaling_statistics(split).round(6).to_string())

    folds, summary = training_cross_validation(split)
    evaluation = evaluate_models(split)
    export_results(split, evaluation, folds, summary, output)
    plot_evaluation(evaluation, output)
    plot_cv(summary, output)

    for name, report in evaluation.reports.items():
        print(f"\n{name}\n{report}")
    print(evaluation.metrics[METRIC_NAMES].round(4).to_string())
    print("\nCV on train:")
    print(summary.round(4).to_string())
    print(f"\nResults: {output.resolve()}")


if __name__ == "__main__":
    main()
