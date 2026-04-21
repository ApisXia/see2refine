#!/usr/bin/env python3
"""
Plot distribution of best kernel scores from train_sampling_times_log.csv
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
from pathlib import Path


def plot_score_distribution(log_file: Path):
    """
    Plot distribution of best kernel scores.

    Args:
        log_file: Path to train_sampling_times_log.csv
    """
    # Load data
    df = pd.read_csv(log_file)

    # Create plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Best Kernel Score Distribution & Source Analysis", fontsize=16)

    # Histogram
    axes[0, 0].hist(df["best_kernel_score"], bins=30, alpha=0.7, edgecolor="black")
    axes[0, 0].set_title("Histogram")
    axes[0, 0].set_xlabel("Best Kernel Score")
    axes[0, 0].set_ylabel("Frequency")

    # Violin plot
    sns.violinplot(y=df["best_kernel_score"], ax=axes[0, 1])
    axes[0, 1].set_title("Violin Plot")
    axes[0, 1].set_ylabel("Best Kernel Score")

    # Density plot
    sns.kdeplot(data=df, x="best_kernel_score", ax=axes[0, 2])
    axes[0, 2].set_title("Density Plot")
    axes[0, 2].set_xlabel("Best Kernel Score")

    # Merge similar source names and get distribution
    df_merged = df.copy()
    df_merged["best_source_name"] = df_merged["best_source_name"].replace(
        {
            "openai1": "GPT-4.1-mini",
            "openai2": "GPT-4.1-mini",
            "haiku1": "Claude-Haiku-3",
            "haiku2": "Claude-Haiku-3",
            "qwen1": "Qwen3-235B",
            "qwen2": "Qwen3-235B",
        }
    )

    source_counts = df_merged["best_source_name"].value_counts()
    source_percentages = (source_counts / len(df_merged)) * 100

    axes[1, 0].pie(
        source_counts.values,
        labels=source_counts.index,
        autopct="%1.1f%%",
        startangle=90,
    )
    axes[1, 0].set_title("Best Score Source Distribution")

    # Bar chart for source counts
    axes[1, 1].bar(source_counts.index, source_counts.values)
    axes[1, 1].set_title("Best Score Source Counts")
    axes[1, 1].set_xlabel("Source Name")
    axes[1, 1].set_ylabel("Count")
    axes[1, 1].tick_params(axis="x", rotation=45)

    # Summary statistics
    stats = df["best_kernel_score"].describe()
    source_stats = "\n".join(
        [
            f"{name}: {count} ({pct:.1f}%)"
            for name, count, pct in zip(
                source_counts.index, source_counts.values, source_percentages.values
            )
        ]
    )

    stats_text = f"""Score Statistics:
    Count: {stats['count']:.0f}
    Mean: {stats['mean']:.3f}
    Std: {stats['std']:.3f}
    Min: {stats['min']:.3f}
    25%: {stats['25%']:.3f}
    50%: {stats['50%']:.3f}
    75%: {stats['75%']:.3f}
    Max: {stats['max']:.3f}
    
    Source Distribution:
    {source_stats}
    """
    axes[1, 2].text(
        0.05,
        0.95,
        stats_text,
        fontsize=10,
        verticalalignment="top",
        transform=axes[1, 2].transAxes,
    )
    axes[1, 2].set_title("Summary Statistics")
    axes[1, 2].axis("off")

    plt.tight_layout()

    # Save to same directory as log file
    output_path = log_file.parent / "best_kernel_score_distribution.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Plot saved to: {output_path}")

    plt.close()


def plot_gap_distribution(log_file: Path):
    """
    Plot distribution of gaps between best and worst scores per ID.

    Args:
        log_file: Path to train_sampling_times_log.csv
    """
    # Load data
    df = pd.read_csv(log_file)

    # Create violin plot for gap distribution
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    # Violin plot
    sns.violinplot(y=df["gap"], ax=ax)
    ax.set_title("Distribution of Score Gaps (Best - Worst per ID)", fontsize=14)
    ax.set_ylabel("Score Gap")

    # Add statistics
    stats = df["gap"].describe()
    stats_text = f"""Gap Statistics:
Count: {stats['count']:.0f}
Mean: {stats['mean']:.3f}
Std: {stats['std']:.3f}
Min: {stats['min']:.3f}
25%: {stats['25%']:.3f}
50%: {stats['50%']:.3f}
75%: {stats['75%']:.3f}
Max: {stats['max']:.3f}"""

    ax.text(
        0.02,
        0.98,
        stats_text,
        fontsize=10,
        verticalalignment="top",
        transform=ax.transAxes,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"),
    )

    plt.tight_layout()

    # Save plot
    output_path = log_file.parent / "gap_distribution.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Gap distribution plot saved to: {output_path}")

    plt.close()


def plot_minimum_distribution(log_file: Path):
    """
    Plot distribution of minimum (worst) scores per ID.

    Args:
        log_file: Path to train_sampling_times_log.csv
    """
    # Load data
    df = pd.read_csv(log_file)

    # Create violin plot for minimum score distribution
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    # Violin plot
    sns.violinplot(y=df["worst_score"], ax=ax)
    ax.set_title("Distribution of Minimum (Worst) Scores per ID", fontsize=14)
    ax.set_ylabel("Worst Score")

    # Add statistics
    stats = df["worst_score"].describe()
    stats_text = f"""Worst Score Statistics:
Count: {stats['count']:.0f}
Mean: {stats['mean']:.3f}
Std: {stats['std']:.3f}
Min: {stats['min']:.3f}
25%: {stats['25%']:.3f}
50%: {stats['50%']:.3f}
75%: {stats['75%']:.3f}
Max: {stats['max']:.3f}"""

    ax.text(
        0.02,
        0.98,
        stats_text,
        fontsize=10,
        verticalalignment="top",
        transform=ax.transAxes,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"),
    )

    plt.tight_layout()

    # Save plot
    output_path = log_file.parent / "minimum_distribution.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Minimum distribution plot saved to: {output_path}")

    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Plot distribution of kernel scores, gaps, and minimum scores"
    )
    parser.add_argument(
        "--log_file",
        type=Path,
        required=True,
        help="Path to train_sampling_times_log.csv",
    )

    args = parser.parse_args()

    print(f"Loading data from: {args.log_file}")

    # Generate all plots
    plot_score_distribution(args.log_file)
    plot_gap_distribution(args.log_file)
    plot_minimum_distribution(args.log_file)


if __name__ == "__main__":
    main()
