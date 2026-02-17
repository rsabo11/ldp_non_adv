from __future__ import annotations

from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Ensure pandas handles NaN properly
pd.options.mode.chained_assignment = None

# Set style for professional plots
sns.set_style("whitegrid")
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.size"] = 11
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["savefig.bbox"] = "tight"


DatasetName = Literal["adult", "compas", "german", "communities"]
NoiseKind = Literal["laplace", "gaussian", "rr_exponential"]


def load_results(csv_path: str | Path) -> pd.DataFrame:
    """Load results CSV and return DataFrame."""
    df = pd.read_csv(csv_path)
    return df


def aggregate_across_seeds(
    df: pd.DataFrame,
    groupby_cols: list[str],
    metric_cols: list[str],
) -> pd.DataFrame:
    """
    Aggregate metrics across seeds: compute mean and std.

    Returns DataFrame with mean and std columns for each metric.
    """
    agg_dict = {}
    for col in metric_cols:
        if col in df.columns:
            agg_dict[col] = ["mean", "std"]

    grouped = df.groupby(groupby_cols, dropna=False).agg(agg_dict)
    # Flatten MultiIndex columns properly
    if isinstance(grouped.columns, pd.MultiIndex):
        grouped.columns = ["_".join(str(c) for c in col if c).strip()
                           for col in grouped.columns.values]
    grouped = grouped.reset_index()
    return grouped


def get_max_leakage(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each configuration, get maximum leakage across all attacker models.
    Also averages across utility_model to get one point per hyperparameter configuration.
    Returns DataFrame with max leakage metrics.
    """
    leakage_cols = ["leakage_accuracy",
                    "leakage_balanced_accuracy", "leakage_auc"]
    available_cols = [c for c in leakage_cols if c in df.columns]

    if not available_cols:
        return df

    # If leakage_model column doesn't exist, return as-is
    if "leakage_model" not in df.columns:
        return df

    # Group by hyperparameter columns only (not metrics, not model names)
    # This gives us one point per hyperparameter configuration
    groupby_cols = ["dataset", "baseline", "seed",
                    "noise", "epsilon", "beta", "lambda"]
    groupby_cols = [c for c in groupby_cols if c in df.columns]

    # For each hyperparameter config, take max leakage and mean utility
    agg_dict = {col: "max" for col in available_cols}

    # Average utility metrics across utility_model
    utility_cols = [c for c in df.columns if c.startswith(
        "utility_") and c not in ["utility_task", "utility_model"]]
    for col in utility_cols:
        if col in df.columns:
            agg_dict[col] = "mean"

    # Average fairness metrics
    fairness_cols = [c for c in df.columns if c.startswith("fairness_")]
    for col in fairness_cols:
        if col in df.columns:
            agg_dict[col] = "mean"

    # Keep utility_task (should be same within group)
    if "utility_task" in df.columns:
        agg_dict["utility_task"] = "first"

    max_df = df.groupby(groupby_cols, dropna=False).agg(agg_dict)
    max_df = max_df.reset_index(drop=False)

    # Add columns indicating aggregation
    max_df["leakage_model"] = "max"
    if "utility_model" in df.columns:
        max_df["utility_model"] = "mean"

    return max_df


def plot_pareto_frontier(
    df: pd.DataFrame,
    dataset: DatasetName,
    output_dir: Path,
    utility_metric: str = "utility_auc",
    leakage_metric: str = "leakage_auc",
) -> None:
    """
    Plot Trade-Off: utility vs leakage for both baselines.
    Uses maximum leakage across attacker models.
    """
    # Filter dataset
    df_ds = df[df["dataset"] == dataset].copy()
    if df_ds.empty:
        return

    # Auto-detect utility metric if not available
    if utility_metric not in df_ds.columns or df_ds[utility_metric].notna().sum() == 0:
        # Try to find available utility metric
        if "utility_r2" in df_ds.columns and df_ds["utility_r2"].notna().any():
            utility_metric = "utility_r2"
        elif "utility_accuracy" in df_ds.columns and df_ds["utility_accuracy"].notna().any():
            utility_metric = "utility_accuracy"
        else:
            print(f"    Warning: No utility metric available for {dataset}")
            return

    # Get max leakage
    df_max = get_max_leakage(df_ds)

    # Aggregate across seeds if multiple seeds exist
    if "seed" in df_max.columns and df_max["seed"].nunique() > 1:
        groupby_cols = [
            "baseline",
            "noise",
            "epsilon",
            "beta",
            "lambda",
            "utility_model",
        ]
        groupby_cols = [c for c in groupby_cols if c in df_max.columns]
        df_agg = aggregate_across_seeds(
            df_max,
            groupby_cols,
            [utility_metric, leakage_metric],
        )
        utility_col = f"{utility_metric}_mean"
        leakage_col = f"{leakage_metric}_mean"
        utility_err = f"{utility_metric}_std"
        leakage_err = f"{leakage_metric}_std"
    else:
        df_agg = df_max
        utility_col = utility_metric
        leakage_col = leakage_metric
        utility_err = None
        leakage_err = None

    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot V-FRE (separate by noise mechanism)
    df_ldp = df_agg[df_agg["baseline"] == "ldp_vae"].copy()
    if not df_ldp.empty:
        noise_label = {
            "laplace": "Laplace",
            "gaussian": "Gaussian",
            "rr_exponential": "Exponential",
        }
        for noise in ["laplace", "gaussian", "rr_exponential"]:
            df_noise = df_ldp[df_ldp["noise"] == noise]
            if df_noise.empty:
                continue
            if utility_err and utility_err in df_noise.columns:
                x_vals = df_noise[leakage_col].dropna().values
                y_vals = df_noise[utility_col].dropna().values
                x_err = df_noise[leakage_err].dropna(
                ).values if leakage_err in df_noise.columns else None
                y_err = df_noise[utility_err].dropna().values
                if len(x_vals) > 0 and len(y_vals) > 0:
                    ax.errorbar(
                        x_vals,
                        y_vals,
                        xerr=x_err if x_err is not None and len(
                            x_err) == len(x_vals) else None,
                        yerr=y_err if len(y_err) == len(y_vals) else None,
                        label=f"V-FRE ({noise_label.get(noise, noise)})",
                        # label=f"LDP-VAE ({noise})",
                        marker="o",
                        markersize=6,
                        alpha=0.7,
                        capsize=3,
                        linestyle="",
                    )
            else:
                # Convert to numpy arrays to ensure proper plotting
                x_vals = df_noise[leakage_col].dropna().values
                y_vals = df_noise[utility_col].dropna().values
                if len(x_vals) > 0 and len(y_vals) > 0:
                    ax.scatter(
                        x_vals,
                        y_vals,
                        label=f"V-FRE ({noise_label.get(noise, noise)})",
                        # label=f"LDP-VAE ({noise})",
                        marker="o",
                        s=60,
                        alpha=0.7,
                    )

    # Plot CFair
    df_cfair = df_agg[df_agg["baseline"] == "cfair"].copy()
    if not df_cfair.empty:
        if utility_err and utility_err in df_cfair.columns:
            x_vals = df_cfair[leakage_col].dropna().values
            y_vals = df_cfair[utility_col].dropna().values
            x_err = df_cfair[leakage_err].dropna(
            ).values if leakage_err in df_cfair.columns else None
            y_err = df_cfair[utility_err].dropna().values
            if len(x_vals) > 0 and len(y_vals) > 0:
                ax.errorbar(
                    x_vals,
                    y_vals,
                    xerr=x_err if x_err is not None and len(
                        x_err) == len(x_vals) else None,
                    yerr=y_err if len(y_err) == len(y_vals) else None,
                    label="CFAIR",
                    marker="s",
                    markersize=6,
                    alpha=0.7,
                    capsize=3,
                    linestyle="",
                )
        else:
            # Convert to numpy arrays to ensure proper plotting
            x_vals = df_cfair[leakage_col].dropna().values
            y_vals = df_cfair[utility_col].dropna().values
            if len(x_vals) > 0 and len(y_vals) > 0:
                ax.scatter(
                    x_vals,
                    y_vals,
                    label="CFAIR",
                    marker="s",
                    s=60,
                    alpha=0.7,
                )

    # Check for plotting data
    has_data = (not df_ldp.empty and len(df_ldp) > 0) or (
        not df_cfair.empty and len(df_cfair) > 0)
    if not has_data:
        print(f"    Warning: No data for Pareto plot - {dataset}")
        plt.close()
        return

    ax.set_xlabel("Leakage (max {MLP, LR, RF})", fontsize=12)
    ax.set_ylabel("Utility (MLP)", fontsize=12)
    ax.set_title(
        f"Utility vs. Leakage - {dataset.capitalize()}", fontsize=13, fontweight="bold")
    if len(ax.get_legend_handles_labels()[0]) > 0:
        ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(
        output_dir / f"tradeoff_{dataset}_{utility_metric}_vs_{leakage_metric}.png")
    plt.close()


def plot_epsilon_sensitivity(
    df: pd.DataFrame,
    dataset: DatasetName,
    noise: NoiseKind,
    output_dir: Path,
    utility_metric: str = "utility_auc",
    leakage_metric: str = "leakage_auc",
) -> None:
    """
    Plot epsilon sensitivity for V-FRE, with CFair as horizontal reference bands.
    """
    df_ds = df[df["dataset"] == dataset].copy()
    if df_ds.empty:
        return

    df_ldp = df_ds[(df_ds["baseline"] == "ldp_vae") &
                   (df_ds["noise"] == noise)].copy()
    df_cfair = df_ds[df_ds["baseline"] == "cfair"].copy()

    if df_ldp.empty:
        return

    # Get max leakage
    df_ldp_max = get_max_leakage(df_ldp)
    df_cfair_max = get_max_leakage(df_cfair)

    # Aggregate across seeds and other dimensions
    if "seed" in df_ldp_max.columns and df_ldp_max["seed"].nunique() > 1:
        groupby_cols = ["epsilon", "beta", "utility_model"]
        groupby_cols = [c for c in groupby_cols if c in df_ldp_max.columns]
        df_ldp_agg = aggregate_across_seeds(
            df_ldp_max,
            groupby_cols,
            [utility_metric, leakage_metric],
        )
        utility_col = f"{utility_metric}_mean"
        leakage_col = f"{leakage_metric}_mean"
        utility_err = f"{utility_metric}_std"
        leakage_err = f"{leakage_metric}_std"
    else:
        df_ldp_agg = df_ldp_max
        utility_col = utility_metric
        leakage_col = leakage_metric
        utility_err = None
        leakage_err = None

    # Aggregate CFair (across lambda)
    df_cfair_agg = pd.DataFrame()  # Initialize empty
    cfair_utility_col = None
    cfair_leakage_col = None
    cfair_utility_err = None
    cfair_leakage_err = None

    if not df_cfair_max.empty:
        if "seed" in df_cfair_max.columns and df_cfair_max["seed"].nunique() > 1:
            groupby_cols = ["lambda", "utility_model"]
            groupby_cols = [
                c for c in groupby_cols if c in df_cfair_max.columns]
            df_cfair_agg = aggregate_across_seeds(
                df_cfair_max,
                groupby_cols,
                [utility_metric, leakage_metric],
            )
            cfair_utility_col = f"{utility_metric}_mean"
            cfair_leakage_col = f"{leakage_metric}_mean"
            cfair_utility_err = f"{utility_metric}_std"
            cfair_leakage_err = f"{leakage_metric}_std"
        else:
            df_cfair_agg = df_cfair_max
            cfair_utility_col = utility_metric
            cfair_leakage_col = leakage_metric
            cfair_utility_err = None
            cfair_leakage_err = None

    # Plot utility vs epsilon
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Utility vs epsilon
    # Average across utility_model if it exists
    agg_dict = {
        utility_col: "mean",
        leakage_col: "mean",
    }
    if utility_err and utility_err in df_ldp_agg.columns:
        agg_dict[utility_err] = "mean"
    if leakage_err and leakage_err in df_ldp_agg.columns:
        agg_dict[leakage_err] = "mean"

    if "utility_model" in df_ldp_agg.columns:
        plot_df = df_ldp_agg.groupby(
            ["epsilon", "beta"], dropna=False).agg(agg_dict).reset_index()
    else:
        plot_df = df_ldp_agg

    has_plot_data = False
    for beta in sorted(plot_df["beta"].dropna().unique()):
        df_beta = plot_df[plot_df["beta"] == beta].copy()
        if df_beta.empty:
            continue

        # Sort by epsilon - after aggregation, one row per epsilon
        df_beta = df_beta.sort_values("epsilon").dropna(
            subset=["epsilon", utility_col])
        if len(df_beta) == 0:
            continue

        epsilons = df_beta["epsilon"].tolist()
        utilities = df_beta[utility_col].tolist()

        # Get errors if available
        errors = None
        if utility_err and utility_err in df_beta.columns:
            errors = df_beta[utility_err].tolist()
            # Check if all errors are valid
            if all(pd.notna(e) for e in errors):
                errors = [float(e) for e in errors]
            else:
                errors = None

        if len(epsilons) > 0 and len(utilities) == len(epsilons):
            has_plot_data = True
            epsilons = [float(e) for e in epsilons]
            utilities = [float(u) for u in utilities]
            if errors is not None and len(errors) == len(utilities):
                ax1.errorbar(epsilons, utilities, yerr=errors,
                             label=f"β={beta}", marker="o", capsize=3, linewidth=2, markersize=6)
            else:
                ax1.plot(epsilons, utilities,
                         label=f"β={beta}", marker="o", linewidth=2, markersize=8)

    if not has_plot_data:
        print(
            f"    Warning: No utility data for epsilon sensitivity plot - {dataset} {noise}")
        plt.close(fig)
        return

    # Set labels and title for left panel
    ax1.set_xlabel("ε (epsilon)", fontsize=12)
    ax1.set_ylabel("Utility", fontsize=12)
    ax1.set_title(
        f"Utility vs ε - {dataset.capitalize()} ({noise})", fontsize=12, fontweight="bold")
    handles1, labels1 = ax1.get_legend_handles_labels()
    if len(handles1) > 0:
        ax1.legend(loc="best", fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Add CFair as horizontal band
    if not df_cfair_agg.empty:
        cfair_util_mean = df_cfair_agg[cfair_utility_col].mean()
        if cfair_utility_err and cfair_utility_err in df_cfair_agg.columns:
            cfair_util_std = df_cfair_agg[cfair_utility_err].mean()
            ax1.axhspan(
                cfair_util_mean - cfair_util_std,
                cfair_util_mean + cfair_util_std,
                alpha=0.2,
                color="red",
                label="CFair (mean ± std)",
            )
        ax1.axhline(cfair_util_mean, color="red", linestyle="--",
                    linewidth=2, label="CFair (mean)")

    ax1.set_xlabel("ε (epsilon)", fontsize=12)
    ax1.set_ylabel("Utility", fontsize=12)
    ax1.set_title(
        f"Utility vs ε - {dataset.capitalize()} ({noise})", fontsize=12, fontweight="bold")
    ax1.legend(loc="best", fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Right: Leakage vs epsilon
    has_plot_data_leak = False
    for beta in sorted(plot_df["beta"].dropna().unique()):
        df_beta = plot_df[plot_df["beta"] == beta].copy()
        if df_beta.empty:
            continue

        # Sort by epsilon - after aggregation, one row per epsilon
        df_beta = df_beta.sort_values("epsilon").dropna(
            subset=["epsilon", leakage_col])
        if len(df_beta) == 0:
            continue

        epsilons = df_beta["epsilon"].tolist()
        leakages = df_beta[leakage_col].tolist()

        # Get errors if available
        errors = None
        if leakage_err and leakage_err in df_beta.columns:
            errors = df_beta[leakage_err].tolist()
            if all(pd.notna(e) for e in errors):
                errors = [float(e) for e in errors]
            else:
                errors = None

        if len(epsilons) > 0 and len(leakages) == len(epsilons):
            has_plot_data_leak = True
            epsilons = [float(e) for e in epsilons]
            leakages = [float(l) for l in leakages]
            if errors is not None and len(errors) == len(leakages):
                ax2.errorbar(epsilons, leakages, yerr=errors,
                             label=f"β={beta}", marker="o", capsize=3, linewidth=2, markersize=6)
            else:
                ax2.plot(epsilons, leakages,
                         label=f"β={beta}", marker="o", linewidth=2, markersize=8)

    if not has_plot_data_leak:
        print(
            f"    Warning: No leakage data for epsilon sensitivity plot - {dataset} {noise}")
        plt.close(fig)
        return

    # Add CFair as horizontal band for leakage
    if not df_cfair_agg.empty and cfair_leakage_col:
        cfair_leak_mean = df_cfair_agg[cfair_leakage_col].mean()
        if cfair_leakage_err and cfair_leakage_err in df_cfair_agg.columns:
            cfair_leak_std = df_cfair_agg[cfair_leakage_err].mean()
            ax2.axhspan(
                cfair_leak_mean - cfair_leak_std,
                cfair_leak_mean + cfair_leak_std,
                alpha=0.2,
                color="red",
                label="CFair (mean ± std)",
            )
        ax2.axhline(cfair_leak_mean, color="red", linestyle="--",
                    linewidth=2, label="CFair (mean)")

    # Set labels for right panel
    ax2.set_xlabel("ε (epsilon)", fontsize=12)
    ax2.set_ylabel("Leakage (max across attackers)", fontsize=12)
    ax2.set_title(
        f"Leakage vs ε - {dataset.capitalize()} ({noise})", fontsize=12, fontweight="bold")
    handles2, labels2 = ax2.get_legend_handles_labels()
    if len(handles2) > 0:
        ax2.legend(loc="best", fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / f"epsilon_sensitivity_{dataset}_{noise}.png")
    plt.close()


def plot_hyperparameter_heatmap(
    df: pd.DataFrame,
    dataset: DatasetName,
    baseline: Literal["ldp_vae", "cfair"],
    output_dir: Path,
    metric: str = "leakage_auc",
) -> None:
    """
    Plot hyperparameter heatmap: beta vs epsilon for LDP-VAE, or lambda distribution for CFair.
    """
    df_ds = df[df["dataset"] == dataset].copy()
    if df_ds.empty:
        return

    df_base = df_ds[df_ds["baseline"] == baseline].copy()
    if df_base.empty:
        return

    # Get max leakage
    df_max = get_max_leakage(df_base)

    # Aggregate across seeds
    if "seed" in df_max.columns and df_max["seed"].nunique() > 1:
        if baseline == "ldp_vae":
            groupby_cols = ["epsilon", "beta", "noise", "utility_model"]
        else:
            groupby_cols = ["lambda", "utility_model"]
        groupby_cols = [c for c in groupby_cols if c in df_max.columns]
        df_agg = aggregate_across_seeds(df_max, groupby_cols, [metric])
        metric_col = f"{metric}_mean"
    else:
        df_agg = df_max
        metric_col = metric

    if baseline == "ldp_vae":
        # Heatmap: beta vs epsilon (separate by noise)
        for noise in ["laplace", "gaussian", "rr_exponential"]:
            df_noise = df_agg[df_agg["noise"] == noise]
            if df_noise.empty:
                continue

            # Average across utility models if multiple
            pivot_cols = ["epsilon", "beta"]
            if "utility_model" in df_noise.columns:
                df_noise = df_noise.groupby(pivot_cols, dropna=False)[
                    metric_col].mean().reset_index()

            pivot = df_noise.pivot(
                index="beta", columns="epsilon", values=metric_col)

            fig, ax = plt.subplots(figsize=(10, 6))
            sns.heatmap(
                pivot,
                annot=True,
                fmt=".3f",
                cmap="viridis",
                cbar_kws={"label": metric.replace("_", " ").title()},
                ax=ax,
            )
            ax.set_xlabel("ε (epsilon)", fontsize=12)
            ax.set_ylabel("β (beta)", fontsize=12)
            ax.set_title(
                f"Hyperparameter Heatmap - {dataset.capitalize()} ({noise})",
                fontsize=13,
                fontweight="bold",
            )
            plt.tight_layout()
            output_dir.mkdir(parents=True, exist_ok=True)
            plt.savefig(
                output_dir / f"heatmap_{dataset}_{baseline}_{noise}_{metric}.png")
            plt.close()
    else:
        # CFair: bar plot or line plot of lambda vs metric
        if "utility_model" in df_agg.columns:
            df_agg = df_agg.groupby("lambda", dropna=False)[
                metric_col].mean().reset_index()

        fig, ax = plt.subplots(figsize=(8, 5))
        lambdas = sorted(df_agg["lambda"].unique())
        values = [df_agg[df_agg["lambda"] == lam][metric_col].mean()
                  for lam in lambdas]
        ax.plot(lambdas, values, marker="o", linewidth=2, markersize=8)
        ax.set_xlabel("λ (lambda)", fontsize=12)
        ax.set_ylabel(metric.replace("_", " ").title(), fontsize=12)
        ax.set_title(
            f"Hyperparameter Sensitivity - {dataset.capitalize()} (CFair)", fontsize=13, fontweight="bold")
        ax.set_xscale("log")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        output_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_dir / f"heatmap_{dataset}_{baseline}_{metric}.png")
        plt.close()


def plot_stability_analysis(
    df: pd.DataFrame,
    dataset: DatasetName,
    output_dir: Path,
    leakage_metric: str = "leakage_auc",
    utility_metric: str = "utility_auc",
) -> None:
    """
    Plot training stability: standard deviation across seeds vs leakage.
    Shows how stable each baseline is across multiple runs.
    """
    df_ds = df[df["dataset"] == dataset].copy()
    if df_ds.empty:
        return

    # Need multiple seeds for stability analysis
    if "seed" not in df_ds.columns or df_ds["seed"].nunique() < 2:
        print(
            f"    Warning: Need at least 2 seeds for stability analysis - {dataset}")
        return

    # Get max leakage per configuration
    df_max = get_max_leakage(df_ds)

    # Group by hyperparameters (excluding seed) and compute std across seeds
    groupby_cols = ["dataset", "baseline",
                    "noise", "epsilon", "beta", "lambda"]
    groupby_cols = [c for c in groupby_cols if c in df_max.columns]

    # Compute mean and std across seeds for leakage and utility
    agg_dict = {
        leakage_metric: ["mean", "std"],
        utility_metric: ["mean", "std"],
    }
    # Add fairness if available
    if "fairness_dp_gap" in df_max.columns:
        agg_dict["fairness_dp_gap"] = ["mean", "std"]
    if "fairness_eo_gap" in df_max.columns:
        agg_dict["fairness_eo_gap"] = ["mean", "std"]

    df_stability = df_max.groupby(groupby_cols, dropna=False).agg(agg_dict)
    df_stability.columns = ["_".join(
        str(c) for c in col if c).strip() for col in df_stability.columns.values]
    df_stability = df_stability.reset_index()

    # Plot: leakage std vs leakage mean (stability vs performance)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    leakage_mean_col = f"{leakage_metric}_mean"
    leakage_std_col = f"{leakage_metric}_std"
    utility_mean_col = f"{utility_metric}_mean"
    utility_std_col = f"{utility_metric}_std"

    if leakage_mean_col not in df_stability.columns or leakage_std_col not in df_stability.columns:
        plt.close(fig)
        return

    # Left plot: Leakage stability (std vs mean leakage)
    ax1 = axes[0]
    for baseline in ["ldp_vae", "cfair"]:
        df_base = df_stability[df_stability["baseline"] == baseline].copy()
        if df_base.empty:
            continue

        x_vals = df_base[leakage_mean_col].dropna().values
        y_vals = df_base[leakage_std_col].dropna().values

        if len(x_vals) > 0 and len(y_vals) > 0:
            mask = ~(np.isnan(x_vals) | np.isnan(y_vals))
            x_vals = x_vals[mask]
            y_vals = y_vals[mask]

            if len(x_vals) > 0:
                label = "LDP-VAE" if baseline == "ldp_vae" else "CFair"
                ax1.scatter(x_vals, y_vals, label=label, alpha=0.7, s=60)

    ax1.set_xlabel(
        f"Mean {leakage_metric.replace('_', ' ').title()}", fontsize=12)
    ax1.set_ylabel(
        f"Std {leakage_metric.replace('_', ' ').title()}", fontsize=12)
    ax1.set_title("Leakage Stability Across Seeds",
                  fontsize=13, fontweight="bold")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Right plot: Utility stability (std vs mean utility)
    ax2 = axes[1]
    for baseline in ["ldp_vae", "cfair"]:
        df_base = df_stability[df_stability["baseline"] == baseline].copy()
        if df_base.empty:
            continue

        x_vals = df_base[utility_mean_col].dropna().values
        y_vals = df_base[utility_std_col].dropna().values

        if len(x_vals) > 0 and len(y_vals) > 0:
            mask = ~(np.isnan(x_vals) | np.isnan(y_vals))
            x_vals = x_vals[mask]
            y_vals = y_vals[mask]

            if len(x_vals) > 0:
                label = "LDP-VAE" if baseline == "ldp_vae" else "CFair"
                ax2.scatter(x_vals, y_vals, label=label, alpha=0.7, s=60)

    ax2.set_xlabel(
        f"Mean {utility_metric.replace('_', ' ').title()}", fontsize=12)
    ax2.set_ylabel(
        f"Std {utility_metric.replace('_', ' ').title()}", fontsize=12)
    ax2.set_title("Utility Stability Across Seeds",
                  fontsize=13, fontweight="bold")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(
        output_dir / f"stability_{dataset}_{leakage_metric}_vs_{utility_metric}.png")
    plt.close()


def plot_fairness_stability(
    df: pd.DataFrame,
    dataset: DatasetName,
    output_dir: Path,
) -> None:
    """
    Plot fairness stability: standard deviation across seeds for fairness metrics.
    """
    df_ds = df[df["dataset"] == dataset].copy()
    if df_ds.empty:
        return

    # Filter to binary classification
    if "utility_task" in df_ds.columns:
        df_ds = df_ds[df_ds["utility_task"] == "binary"]

    if df_ds.empty:
        return

    if "seed" not in df_ds.columns or df_ds["seed"].nunique() < 2:
        return

    if "fairness_dp_gap" not in df_ds.columns or "fairness_eo_gap" not in df_ds.columns:
        return

    # Get max leakage
    df_max = get_max_leakage(df_ds)

    # Group by hyperparameters and compute std across seeds
    groupby_cols = ["dataset", "baseline",
                    "noise", "epsilon", "beta", "lambda"]
    groupby_cols = [c for c in groupby_cols if c in df_max.columns]

    agg_dict = {
        "fairness_dp_gap": ["mean", "std"],
        "fairness_eo_gap": ["mean", "std"],
    }

    df_stability = df_max.groupby(groupby_cols, dropna=False).agg(agg_dict)
    df_stability.columns = ["_".join(
        str(c) for c in col if c).strip() for col in df_stability.columns.values]
    df_stability = df_stability.reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # DP gap stability
    ax1 = axes[0]
    for baseline in ["ldp_vae", "cfair"]:
        df_base = df_stability[df_stability["baseline"] == baseline].copy()
        if df_base.empty:
            continue

        x_vals = df_base["fairness_dp_gap_mean"].dropna().values
        y_vals = df_base["fairness_dp_gap_std"].dropna().values

        if len(x_vals) > 0 and len(y_vals) > 0:
            mask = ~(np.isnan(x_vals) | np.isnan(y_vals))
            x_vals = x_vals[mask]
            y_vals = y_vals[mask]

            if len(x_vals) > 0:
                label = "LDP-VAE" if baseline == "ldp_vae" else "CFair"
                ax1.scatter(x_vals, y_vals, label=label, alpha=0.7, s=60)

    ax1.set_xlabel("Mean DP Gap", fontsize=12)
    ax1.set_ylabel("Std DP Gap", fontsize=12)
    ax1.set_title("Demographic Parity Stability",
                  fontsize=13, fontweight="bold")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # EO gap stability
    ax2 = axes[1]
    for baseline in ["ldp_vae", "cfair"]:
        df_base = df_stability[df_stability["baseline"] == baseline].copy()
        if df_base.empty:
            continue

        x_vals = df_base["fairness_eo_gap_mean"].dropna().values
        y_vals = df_base["fairness_eo_gap_std"].dropna().values

        if len(x_vals) > 0 and len(y_vals) > 0:
            mask = ~(np.isnan(x_vals) | np.isnan(y_vals))
            x_vals = x_vals[mask]
            y_vals = y_vals[mask]

            if len(x_vals) > 0:
                label = "LDP-VAE" if baseline == "ldp_vae" else "CFair"
                ax2.scatter(x_vals, y_vals, label=label, alpha=0.7, s=60)

    ax2.set_xlabel("Mean EO Gap", fontsize=12)
    ax2.set_ylabel("Std EO Gap", fontsize=12)
    ax2.set_title("Equalized Odds Stability", fontsize=13, fontweight="bold")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / f"fairness_stability_{dataset}.png")
    plt.close()


# def plot_fairness_metrics(
#     df: pd.DataFrame,
#     dataset: DatasetName,
#     output_dir: Path,
#     utility_metric: str = "utility_auc",
# ) -> None:
#     """
#     Plot fairness metrics (DP gap, EO gap) vs utility and leakage.
#     """
#     noise_label = {
#         "laplace": "Laplace",
#         "gaussian": "Gaussian",
#         "rr_exponential": "Exponential",
#     }
#     df_ds = df[df["dataset"] == dataset].copy()
#     if df_ds.empty:
#         return

#     # Filter to binary classification (fairness only computed for binary)
#     if "utility_task" in df_ds.columns:
#         df_ds = df_ds[df_ds["utility_task"] == "binary"]

#     if df_ds.empty:
#         print(
#             f"    Warning: No binary classification data for fairness plot - {dataset}")
#         return

#     if "fairness_dp_gap" not in df_ds.columns or "fairness_eo_gap" not in df_ds.columns:
#         print(f"    Warning: Fairness metrics not available for {dataset}")
#         return

#     # Check if we have any non-null fairness data
#     if df_ds["fairness_dp_gap"].notna().sum() == 0 or df_ds["fairness_eo_gap"].notna().sum() == 0:
#         print(f"    Warning: No valid fairness data for {dataset}")
#         return

#     # Get max leakage
#     df_max = get_max_leakage(df_ds)

#     # Aggregate across seeds
#     if "seed" in df_max.columns and df_max["seed"].nunique() > 1:
#         groupby_cols = [
#             "baseline",
#             "noise",
#             "epsilon",
#             "beta",
#             "lambda",
#             "utility_model",
#         ]
#         groupby_cols = [c for c in groupby_cols if c in df_max.columns]
#         df_agg = aggregate_across_seeds(
#             df_max,
#             groupby_cols,
#             [utility_metric, "leakage_auc", "fairness_dp_gap", "fairness_eo_gap"],
#         )
#         utility_col = f"{utility_metric}_mean"
#         leakage_col = "leakage_auc_mean"
#         dp_col = "fairness_dp_gap_mean"
#         eo_col = "fairness_eo_gap_mean"
#     else:
#         df_agg = df_max
#         utility_col = utility_metric
#         leakage_col = "leakage_auc"
#         dp_col = "fairness_dp_gap"
#         eo_col = "fairness_eo_gap"

#     fig, axes = plt.subplots(2, 2, figsize=(14, 10))

#     # Top-left: DP gap vs Utility
#     ax = axes[0, 0]
#     for baseline in ["ldp_vae", "cfair"]:
#         df_base = df_agg[df_agg["baseline"] == baseline].copy()
#         if df_base.empty:
#             continue
#         if baseline == "ldp_vae":
#             for noise in ["laplace", "gaussian", "rr_exponential"]:
#                 df_noise = df_base[df_base["noise"] == noise]
#                 if not df_noise.empty:
#                     x_vals = df_noise[utility_col].dropna().values
#                     y_vals = df_noise[dp_col].dropna().values
#                     if len(x_vals) > 0 and len(y_vals) > 0:
#                         ax.scatter(
#                             x_vals,
#                             y_vals,
#                             # label=f"V-FRE ({noise})",
#                             label=f"V-FRE ({noise_label.get(noise, noise)})",
#                             marker="o",
#                             s=60,
#                             alpha=0.7,
#                         )
#         else:
#             x_vals = df_base[utility_col].dropna().values
#             y_vals = df_base[dp_col].dropna().values
#             if len(x_vals) > 0 and len(y_vals) > 0:
#                 ax.scatter(
#                     x_vals,
#                     y_vals,
#                     label="CFAIR",
#                     marker="s",
#                     s=60,
#                     alpha=0.7,
#                 )
#     ax.set_xlabel("Utility", fontsize=11)
#     ax.set_ylabel("DP Gap", fontsize=11)
#     ax.set_title("Demographic Parity Gap vs. Utility",
#                  fontsize=12, fontweight="bold")
#     ax.legend(loc="best", fontsize=9)
#     ax.grid(True, alpha=0.3)

#     # Top-right: DP gap vs Leakage
#     ax = axes[0, 1]
#     for baseline in ["ldp_vae", "cfair"]:
#         df_base = df_agg[df_agg["baseline"] == baseline].copy()
#         if df_base.empty:
#             continue
#         if baseline == "ldp_vae":
#             for noise in ["laplace", "gaussian", "rr_exponential"]:
#                 df_noise = df_base[df_base["noise"] == noise]
#                 if not df_noise.empty:
#                     x_vals = df_noise[leakage_col].dropna().values
#                     y_vals = df_noise[dp_col].dropna().values
#                     if len(x_vals) > 0 and len(y_vals) > 0:
#                         ax.scatter(
#                             x_vals,
#                             y_vals,
#                             # label=f"V-FRE ({noise})",
#                             label=f"V-FRE ({noise_label.get(noise, noise)})",
#                             marker="o",
#                             s=60,
#                             alpha=0.7,
#                         )
#         else:
#             x_vals = df_base[leakage_col].dropna().values
#             y_vals = df_base[dp_col].dropna().values
#             if len(x_vals) > 0 and len(y_vals) > 0:
#                 ax.scatter(
#                     x_vals,
#                     y_vals,
#                     label="CFAIR",
#                     marker="s",
#                     s=60,
#                     alpha=0.7,
#                 )
#     ax.set_xlabel("Leakage (max {MLP, LR, RF})", fontsize=11)
#     ax.set_ylabel("DP Gap", fontsize=11)
#     ax.set_title("Demographic Parity Gap vs. Leakage",
#                  fontsize=12, fontweight="bold")
#     ax.legend(loc="best", fontsize=9)
#     ax.grid(True, alpha=0.3)

#     # Bottom-left: EO gap vs Utility
#     ax = axes[1, 0]
#     for baseline in ["ldp_vae", "cfair"]:
#         df_base = df_agg[df_agg["baseline"] == baseline].copy()
#         if df_base.empty:
#             continue
#         if baseline == "ldp_vae":
#             for noise in ["laplace", "gaussian", "rr_exponential"]:
#                 df_noise = df_base[df_base["noise"] == noise]
#                 if not df_noise.empty:
#                     x_vals = df_noise[utility_col].dropna().values
#                     y_vals = df_noise[eo_col].dropna().values
#                     if len(x_vals) > 0 and len(y_vals) > 0:
#                         ax.scatter(
#                             x_vals,
#                             y_vals,
#                             # label=f"V-FRE ({noise})",
#                             label=f"V-FRE ({noise_label.get(noise, noise)})",
#                             marker="o",
#                             s=60,
#                             alpha=0.7,
#                         )
#         else:
#             x_vals = df_base[utility_col].dropna().values
#             y_vals = df_base[eo_col].dropna().values
#             if len(x_vals) > 0 and len(y_vals) > 0:
#                 ax.scatter(
#                     x_vals,
#                     y_vals,
#                     label="CFAIR",
#                     marker="s",
#                     s=60,
#                     alpha=0.7,
#                 )
#     ax.set_xlabel("Utility", fontsize=11)
#     ax.set_ylabel("EO Gap", fontsize=11)
#     ax.set_title("Equalized Odds Gap vs. Utility",
#                  fontsize=12, fontweight="bold")
#     ax.legend(loc="best", fontsize=9)
#     ax.grid(True, alpha=0.3)

#     # Bottom-right: EO gap vs Leakage
#     ax = axes[1, 1]
#     for baseline in ["ldp_vae", "cfair"]:
#         df_base = df_agg[df_agg["baseline"] == baseline].copy()
#         if df_base.empty:
#             continue
#         if baseline == "ldp_vae":
#             for noise in ["laplace", "gaussian", "rr_exponential"]:
#                 df_noise = df_base[df_base["noise"] == noise]
#                 if not df_noise.empty:
#                     x_vals = df_noise[leakage_col].dropna().values
#                     y_vals = df_noise[eo_col].dropna().values
#                     if len(x_vals) > 0 and len(y_vals) > 0:
#                         ax.scatter(
#                             x_vals,
#                             y_vals,
#                             # label=f"V-FRE ({noise})",
#                             label=f"V-FRE ({noise_label.get(noise, noise)})",
#                             marker="o",
#                             s=60,
#                             alpha=0.7,
#                         )
#         else:
#             x_vals = df_base[leakage_col].dropna().values
#             y_vals = df_base[eo_col].dropna().values
#             if len(x_vals) > 0 and len(y_vals) > 0:
#                 ax.scatter(
#                     x_vals,
#                     y_vals,
#                     label="CFAIR",
#                     marker="s",
#                     s=60,
#                     alpha=0.7,
#                 )
#     ax.set_xlabel("Leakage (max {MLP, LR, RF})", fontsize=11)
#     ax.set_ylabel("EO Gap", fontsize=11)
#     ax.set_title("Equalized Odds Gap vs. Leakage",
#                  fontsize=12, fontweight="bold")
#     ax.legend(loc="best", fontsize=9)
#     ax.grid(True, alpha=0.3)

#     plt.suptitle(f"Fairness Metrics - {dataset.capitalize()}",
#                  fontsize=14, fontweight="bold", y=0.995)
#     plt.tight_layout()
#     output_dir.mkdir(parents=True, exist_ok=True)
#     plt.savefig(output_dir / f"fairness_{dataset}.png")
#     plt.close()

def plot_fairness_metrics(
    df: pd.DataFrame,
    dataset: DatasetName,
    output_dir: Path,
    utility_metric: str = "utility_auc",
) -> None:
    """
    Plot fairness metrics (DP gap, EO gap, Accuracy Parity gap) vs utility and leakage.
    """
    noise_label = {
        "laplace": "Laplace",
        "gaussian": "Gaussian",
        "rr_exponential": "Exponential",
    }
    df_ds = df[df["dataset"] == dataset].copy()
    if df_ds.empty:
        return

    # Filter to binary classification (fairness only computed for binary)
    if "utility_task" in df_ds.columns:
        df_ds = df_ds[df_ds["utility_task"] == "binary"]

    if df_ds.empty:
        print(
            f"    Warning: No binary classification data for fairness plot - {dataset}")
        return

    if (
        "fairness_dp_gap" not in df_ds.columns
        or "fairness_eo_gap" not in df_ds.columns
        or "fairness_acc_parity_gap" not in df_ds.columns
    ):
        print(f"    Warning: Fairness metrics not available for {dataset}")
        return

    if (
        df_ds["fairness_dp_gap"].notna().sum() == 0
        or df_ds["fairness_eo_gap"].notna().sum() == 0
        or df_ds["fairness_acc_parity_gap"].notna().sum() == 0
    ):
        print(f"    Warning: No valid fairness data for {dataset}")
        return

    # Get max leakage
    df_max = get_max_leakage(df_ds)

    # Aggregate across seeds
    if "seed" in df_max.columns and df_max["seed"].nunique() > 1:
        groupby_cols = [
            "baseline",
            "noise",
            "epsilon",
            "beta",
            "lambda",
            "utility_model",
        ]
        groupby_cols = [c for c in groupby_cols if c in df_max.columns]
        df_agg = aggregate_across_seeds(
            df_max,
            groupby_cols,
            [
                utility_metric,
                "leakage_auc",
                "fairness_dp_gap",
                "fairness_eo_gap",
                "fairness_acc_parity_gap",
            ],
        )
        utility_col = f"{utility_metric}_mean"
        leakage_col = "leakage_auc_mean"
        dp_col = "fairness_dp_gap_mean"
        eo_col = "fairness_eo_gap_mean"
        acc_col = "fairness_acc_parity_gap_mean"
    else:
        df_agg = df_max
        utility_col = utility_metric
        leakage_col = "leakage_auc"
        dp_col = "fairness_dp_gap"
        eo_col = "fairness_eo_gap"
        acc_col = "fairness_acc_parity_gap"

    # 🔴 Grid erweitert auf 3x2
    fig, axes = plt.subplots(3, 2, figsize=(14, 14))

    # ---------------------------
    # ROW 1 — DP
    # ---------------------------
    # DP vs Utility
    ax = axes[0, 0]
    for baseline in ["ldp_vae", "cfair"]:
        df_base = df_agg[df_agg["baseline"] == baseline].copy()
        if df_base.empty:
            continue
        if baseline == "ldp_vae":
            for noise in ["laplace", "gaussian", "rr_exponential"]:
                df_noise = df_base[df_base["noise"] == noise]
                if not df_noise.empty:
                    ax.scatter(
                        df_noise[utility_col],
                        df_noise[dp_col],
                        label=f"V-FRE ({noise_label.get(noise, noise)})",
                        marker="o",
                        s=60,
                        alpha=0.7,
                    )
        else:
            ax.scatter(
                df_base[utility_col],
                df_base[dp_col],
                label="CFAIR",
                marker="s",
                s=60,
                alpha=0.7,
            )

    ax.set_xlabel("Utility", fontsize=11)
    ax.set_ylabel("DP Gap", fontsize=11)
    ax.set_title("Demographic Parity Gap vs. Utility",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)

    # DP vs Leakage
    ax = axes[0, 1]
    for baseline in ["ldp_vae", "cfair"]:
        df_base = df_agg[df_agg["baseline"] == baseline].copy()
        if df_base.empty:
            continue
        if baseline == "ldp_vae":
            for noise in ["laplace", "gaussian", "rr_exponential"]:
                df_noise = df_base[df_base["noise"] == noise]
                if not df_noise.empty:
                    ax.scatter(
                        df_noise[leakage_col],
                        df_noise[dp_col],
                        label=f"V-FRE ({noise_label.get(noise, noise)})",
                        marker="o",
                        s=60,
                        alpha=0.7,
                    )
        else:
            ax.scatter(
                df_base[leakage_col],
                df_base[dp_col],
                label="CFAIR",
                marker="s",
                s=60,
                alpha=0.7,
            )

    ax.set_xlabel("Leakage (max {MLP, LR, RF})", fontsize=11)
    ax.set_ylabel("DP Gap", fontsize=11)
    ax.set_title("Demographic Parity Gap vs. Leakage",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)

    # ---------------------------
    # ROW 2 — EO
    # ---------------------------
    # EO vs Utility
    ax = axes[1, 0]
    for baseline in ["ldp_vae", "cfair"]:
        df_base = df_agg[df_agg["baseline"] == baseline].copy()
        if df_base.empty:
            continue
        ax.scatter(
            df_base[utility_col],
            df_base[eo_col],
            label="CFAIR" if baseline == "cfair" else "V-FRE",
            marker="s" if baseline == "cfair" else "o",
            s=60,
            alpha=0.7,
        )

    ax.set_xlabel("Utility", fontsize=11)
    ax.set_ylabel("EO Gap", fontsize=11)
    ax.set_title("Equalized Odds Gap vs. Utility",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)

    # EO vs Leakage
    ax = axes[1, 1]
    for baseline in ["ldp_vae", "cfair"]:
        df_base = df_agg[df_agg["baseline"] == baseline].copy()
        if df_base.empty:
            continue
        ax.scatter(
            df_base[leakage_col],
            df_base[eo_col],
            label="CFAIR" if baseline == "cfair" else "V-FRE",
            marker="s" if baseline == "cfair" else "o",
            s=60,
            alpha=0.7,
        )

    ax.set_xlabel("Leakage (max {MLP, LR, RF})", fontsize=11)
    ax.set_ylabel("EO Gap", fontsize=11)
    ax.set_title("Equalized Odds Gap vs. Leakage",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)

    # ---------------------------
    # ROW 3 — Accuracy Parity
    # ---------------------------
    # Accuracy vs Utility
    ax = axes[2, 0]
    for baseline in ["ldp_vae", "cfair"]:
        df_base = df_agg[df_agg["baseline"] == baseline].copy()
        if df_base.empty:
            continue
        ax.scatter(
            df_base[utility_col],
            df_base[acc_col],
            label="CFAIR" if baseline == "cfair" else "V-FRE",
            marker="s" if baseline == "cfair" else "o",
            s=60,
            alpha=0.7,
        )

    ax.set_xlabel("Utility", fontsize=11)
    ax.set_ylabel("Accuracy Parity Gap", fontsize=11)
    ax.set_title("Accuracy Parity Gap vs. Utility",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)

    # Accuracy vs Leakage
    ax = axes[2, 1]
    for baseline in ["ldp_vae", "cfair"]:
        df_base = df_agg[df_agg["baseline"] == baseline].copy()
        if df_base.empty:
            continue
        ax.scatter(
            df_base[leakage_col],
            df_base[acc_col],
            label="CFAIR" if baseline == "cfair" else "V-FRE",
            marker="s" if baseline == "cfair" else "o",
            s=60,
            alpha=0.7,
        )

    ax.set_xlabel("Leakage (max {MLP, LR, RF})", fontsize=11)
    ax.set_ylabel("Accuracy Parity Gap", fontsize=11)
    ax.set_title("Accuracy Parity Gap vs. Leakage",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.suptitle(f"Fairness Metrics - {dataset.capitalize()}",
                 fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / f"fairness_{dataset}.png")
    plt.close()
