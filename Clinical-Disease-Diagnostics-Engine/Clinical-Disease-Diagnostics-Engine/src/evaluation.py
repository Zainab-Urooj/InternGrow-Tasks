"""
evaluation.py
-------------
Model evaluation utilities for the Clinical Disease Diagnostics Engine.

Provides:
    * Computation of Accuracy, Precision, Recall, F1, and ROC-AUC.
    * Confusion matrix plotting.
    * ROC curve plotting (single and multi-model comparison).
    * A tidy comparison table across all trained models.
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.utils import OUTPUTS_DIR, get_logger

logger = get_logger(__name__)


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray
) -> Dict[str, float]:
    """Compute standard classification metrics.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        y_proba: Predicted probability of the positive class.

    Returns:
        Dictionary of metric name -> value.
    """
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1 Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_proba),
    }
    return metrics


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, model_name: str = "Best Model"
) -> str:
    """Plot and save a confusion matrix heatmap.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        model_name: Name of the model, used in the plot title.

    Returns:
        Path to the saved figure.
    """
    import seaborn as sns

    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Diabetes", "Diabetes"],
        yticklabels=["No Diabetes", "Diabetes"],
        ax=ax,
        cbar=False,
        linewidths=1,
        linecolor="white",
    )
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    path = os.path.join(OUTPUTS_DIR, "confusion_matrix.png")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved confusion matrix -> %s", path)
    return path


def plot_roc_curve(
    y_true: np.ndarray, model_probabilities: Dict[str, np.ndarray]
) -> str:
    """Plot and save ROC curves for one or more models on the same axes.

    Args:
        y_true: Ground-truth labels (shared across models).
        model_probabilities: Mapping of model name -> predicted probabilities.

    Returns:
        Path to the saved figure.
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    colors = ["#2E86C1", "#E74C3C", "#27AE60", "#8E44AD"]

    for i, (name, proba) in enumerate(model_probabilities.items()):
        fpr, tpr, _ = roc_curve(y_true, proba)
        auc = roc_auc_score(y_true, proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", color=colors[i % len(colors)], linewidth=2)

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")

    path = os.path.join(OUTPUTS_DIR, "roc_curve.png")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved ROC curve -> %s", path)
    return path


def build_comparison_table(results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """Build a tidy comparison dataframe from per-model metric dictionaries.

    Args:
        results: Mapping of model name -> metrics dictionary.

    Returns:
        A dataframe sorted by F1 Score (desc), tie-broken by ROC-AUC (desc).
    """
    df = pd.DataFrame(results).T
    df = df.sort_values(by=["F1 Score", "ROC-AUC"], ascending=[False, False])
    df.index.name = "Model"
    return df


def select_best_model(results: Dict[str, Dict[str, float]]) -> Tuple[str, Dict[str, float]]:
    """Select the best model automatically based on F1 Score (tie-break ROC-AUC).

    Args:
        results: Mapping of model name -> metrics dictionary.

    Returns:
        Tuple of ``(best_model_name, its_metrics_dict)``.
    """
    comparison = build_comparison_table(results)
    best_name = comparison.index[0]
    best_metrics = results[best_name]
    logger.info(
        "Best model selected: %s (F1=%.4f, ROC-AUC=%.4f)",
        best_name,
        best_metrics["F1 Score"],
        best_metrics["ROC-AUC"],
    )
    return best_name, best_metrics


def save_comparison_csv(comparison_df: pd.DataFrame) -> str:
    """Save the model comparison table as a CSV file.

    Args:
        comparison_df: Dataframe returned by ``build_comparison_table``.

    Returns:
        Path to the saved CSV.
    """
    path = os.path.join(OUTPUTS_DIR, "model_comparison.csv")
    comparison_df.to_csv(path)
    logger.info("Saved model comparison table -> %s", path)
    return path
