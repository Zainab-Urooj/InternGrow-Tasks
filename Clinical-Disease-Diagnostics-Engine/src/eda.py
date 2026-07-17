"""
eda.py
------
Exploratory Data Analysis for the Clinical Disease Diagnostics Engine.

Generates and saves professional-quality plots to the ``outputs/`` directory:
    * Class distribution
    * Correlation heatmap
    * Histograms of numerical features
    * Boxplots of numerical features
    * Pair plot (subset of features, for readability)
"""

from __future__ import annotations

import os
from typing import List

import matplotlib

matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.utils import OUTPUTS_DIR, TARGET_COLUMN, get_logger

logger = get_logger(__name__)

sns.set_theme(style="whitegrid", palette="Blues_d")
plt.rcParams["figure.dpi"] = 120


def plot_class_distribution(df: pd.DataFrame, target_column: str = TARGET_COLUMN) -> str:
    """Plot and save the class distribution of the target column."""
    fig, ax = plt.subplots(figsize=(6, 5))
    counts = df[target_column].value_counts().sort_index()
    labels = ["No Diabetes (0)", "Diabetes (1)"] if len(counts) == 2 else counts.index.astype(str)

    bars = ax.bar(labels, counts.values, color=["#2E86C1", "#E74C3C"])
    ax.set_title("Class Distribution", fontsize=14, fontweight="bold")
    ax.set_ylabel("Number of Patients")
    for bar, count in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
                str(count), ha="center", fontweight="bold")

    path = os.path.join(OUTPUTS_DIR, "class_distribution.png")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved class distribution plot -> %s", path)
    return path


def plot_correlation_heatmap(df: pd.DataFrame) -> str:
    """Plot and save a correlation heatmap of numerical features."""
    numeric_df = df.select_dtypes(include=["int64", "float64"])
    corr = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, linewidths=0.5)
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")

    path = os.path.join(OUTPUTS_DIR, "correlation_heatmap.png")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved correlation heatmap -> %s", path)
    return path


def plot_histograms(df: pd.DataFrame, numerical_cols: List[str]) -> str:
    """Plot and save histograms for all numerical features in a grid."""
    n_cols = 3
    n_rows = -(-len(numerical_cols) // n_cols)  # ceil division
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axes = axes.flatten()

    for i, col in enumerate(numerical_cols):
        sns.histplot(df[col], kde=True, ax=axes[i], color="#2E86C1")
        axes[i].set_title(f"Distribution of {col}", fontsize=11)

    for j in range(len(numerical_cols), len(axes)):
        fig.delaxes(axes[j])

    fig.suptitle("Feature Histograms", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    path = os.path.join(OUTPUTS_DIR, "histograms.png")
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved histograms -> %s", path)
    return path


def plot_boxplots(df: pd.DataFrame, numerical_cols: List[str], target_column: str = TARGET_COLUMN) -> str:
    """Plot and save boxplots of numerical features grouped by target class."""
    n_cols = 3
    n_rows = -(-len(numerical_cols) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axes = axes.flatten()

    for i, col in enumerate(numerical_cols):
        sns.boxplot(data=df, x=target_column, y=col, ax=axes[i], palette=["#2E86C1", "#E74C3C"])
        axes[i].set_title(f"{col} by Outcome", fontsize=11)

    for j in range(len(numerical_cols), len(axes)):
        fig.delaxes(axes[j])

    fig.suptitle("Feature Boxplots by Outcome", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    path = os.path.join(OUTPUTS_DIR, "boxplots.png")
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved boxplots -> %s", path)
    return path


def plot_pairplot(df: pd.DataFrame, numerical_cols: List[str], target_column: str = TARGET_COLUMN,
                   max_features: int = 5) -> str:
    """Plot and save a pair plot for a manageable subset of numerical features."""
    subset_cols = numerical_cols[:max_features]
    plot_df = df[subset_cols + [target_column]].copy()
    plot_df[target_column] = plot_df[target_column].map({0: "No Diabetes", 1: "Diabetes"})

    grid = sns.pairplot(plot_df, hue=target_column, palette=["#2E86C1", "#E74C3C"], corner=True)
    grid.fig.suptitle("Pair Plot of Key Features", y=1.02, fontsize=15, fontweight="bold")

    path = os.path.join(OUTPUTS_DIR, "pairplot.png")
    grid.savefig(path)
    plt.close(grid.fig)
    logger.info("Saved pair plot -> %s", path)
    return path


def run_full_eda(df: pd.DataFrame, numerical_cols: List[str]) -> None:
    """Run the complete EDA suite and save all plots to ``outputs/``.

    Args:
        df: Cleaned dataframe (pre-scaling, pre-split).
        numerical_cols: List of numerical feature column names.
    """
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    logger.info("Starting full EDA suite...")
    plot_class_distribution(df)
    plot_correlation_heatmap(df)
    plot_histograms(df, numerical_cols)
    plot_boxplots(df, numerical_cols)
    plot_pairplot(df, numerical_cols)
    logger.info("EDA suite complete. All plots saved to %s", OUTPUTS_DIR)
