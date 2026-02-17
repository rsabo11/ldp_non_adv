from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from models.plotting import (
    load_results,
    plot_epsilon_sensitivity,
    plot_fairness_metrics,
    plot_fairness_stability,
    plot_hyperparameter_heatmap,
    plot_pareto_frontier,
    plot_stability_analysis,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate comparison plots from results CSV")
    p.add_argument(
        "--results-csv",
        type=str,
        default="results/metrics.csv",
        help="Path to results CSV file",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default="results/plots",
        help="Directory to save plots",
    )
    p.add_argument(
        "--datasets",
        type=str,
        default="adult,compas,german,communities",
        help="Comma-separated list of datasets",
    )
    p.add_argument(
        "--utility-metric",
        type=str,
        default="utility_auc",
        choices=["utility_accuracy", "utility_auc", "utility_r2"],
        help="Utility metric to use for plots",
    )
    p.add_argument(
        "--leakage-metric",
        type=str,
        default="leakage_auc",
        choices=["leakage_accuracy",
                 "leakage_balanced_accuracy", "leakage_auc"],
        help="Leakage metric to use for plots",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Load results
    print(f"Loading results from {args.results_csv}...")
    df = load_results(args.results_csv)
    print(f"Loaded {len(df)} rows")

    datasets = [d.strip() for d in args.datasets.split(",")]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate plots for each dataset
    for dataset in datasets:
        print(f"\nGenerating plots for {dataset}...")

        # Auto-detect utility metric for this dataset
        ds_df = df[df["dataset"] == dataset]
        if len(ds_df) == 0:
            print(f"  Skipping {dataset} - no data")
            continue

        # Check if regression or classification
        if "utility_task" in ds_df.columns:
            task = ds_df["utility_task"].iloc[0] if len(
                ds_df) > 0 else "binary"
            if task == "regression":
                util_metric = "utility_r2"
            else:
                util_metric = args.utility_metric
        else:
            util_metric = args.utility_metric

        # 1. Pareto frontier (utility vs leakage)
        print(f"  - Pareto frontier (using {util_metric})...")
        try:
            plot_pareto_frontier(
                df,
                dataset,  # type: ignore[arg-type]
                output_dir,
                utility_metric=util_metric,
                leakage_metric=args.leakage_metric,
            )
        except Exception as e:
            print(f"    Error: {e}")

        # 2. Epsilon sensitivity (for each LDP noise mechanism)
        for noise in ["laplace", "gaussian", "rr_exponential"]:
            print(f"  - Epsilon sensitivity ({noise})...")
            try:
                plot_epsilon_sensitivity(
                    df,
                    dataset,  # type: ignore[arg-type]
                    noise,  # type: ignore[arg-type]
                    output_dir,
                    utility_metric=args.utility_metric,
                    leakage_metric=args.leakage_metric,
                )
            except Exception as e:
                print(f"    Error: {e}")

        # 3. Hyperparameter heatmaps
        for baseline in ["ldp_vae", "cfair"]:
            print(f"  - Hyperparameter heatmap ({baseline})...")
            try:
                plot_hyperparameter_heatmap(
                    df,
                    dataset,  # type: ignore[arg-type]
                    baseline,  # type: ignore[arg-type]
                    output_dir,
                    metric=args.leakage_metric,
                )
            except Exception as e:
                print(f"    Error: {e}")

        # 4. Fairness metrics
        print("  - Fairness metrics...")
        try:
            plot_fairness_metrics(
                df,
                dataset,  # type: ignore[arg-type]
                output_dir,
                utility_metric=args.utility_metric,
            )
        except Exception as e:
            print(f"    Error: {e}")

        # 5. Training stability analysis
        print("  - Training stability analysis...")
        try:
            plot_stability_analysis(
                df,
                dataset,  # type: ignore[arg-type]
                output_dir,
                leakage_metric=args.leakage_metric,
                utility_metric=util_metric,
            )
        except Exception as e:
            print(f"    Error: {e}")

        # 6. Fairness stability (only for binary classification)
        if "utility_task" in ds_df.columns and ds_df["utility_task"].iloc[0] == "binary":
            print("  - Fairness stability...")
            try:
                plot_fairness_stability(
                    df,
                    dataset,  # type: ignore[arg-type]
                    output_dir,
                )
            except Exception as e:
                print(f"    Error: {e}")

    print(f"\nAll plots saved to {output_dir}")


if __name__ == "__main__":
    main()
