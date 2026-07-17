"""
feature_importance.py
----------------------
Generates and saves a feature importance plot for the selected best model.

Logic:
    * If the best model is a Random Forest, use its native
      ``feature_importances_`` attribute.
    * If the best model is an XGBoost classifier, use its native
      ``feature_importances_`` attribute as well (tree-based).
    * Otherwise (e.g. SVM), fall back to Permutation Importance computed on
      the validation set, which is model-agnostic.
"""

from __future__ import annotations

import os
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.utils import OUTPUTS_DIR, RANDOM_STATE, get_logger

logger = get_logger(__name__)


def _plot_importances(names: List[str], importances: np.ndarray, title: str) -> str:
    """Shared plotting logic for a horizontal feature-importance bar chart."""
    order = np.argsort(importances)
    sorted_names = [names[i] for i in order]
    sorted_importances = importances[order]

    fig, ax = plt.subplots(figsize=(8, max(4, len(names) * 0.5)))
    ax.barh(sorted_names, sorted_importances, color="#2E86C1")
    ax.set_xlabel("Importance")
    ax.set_title(title, fontsize=14, fontweight="bold")

    path = os.path.join(OUTPUTS_DIR, "feature_importance.png")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved feature importance plot -> %s", path)
    return path


def generate_feature_importance(
    model,
    model_name: str,
    feature_names: List[str],
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> str:
    """Generate a feature importance plot for the given model.

    Args:
        model: The fitted best model.
        model_name: Name of the model (used to decide the importance method).
        feature_names: Ordered feature names corresponding to model input columns.
        X_val: Validation features (scaled), used for permutation importance
            if the model has no native importances.
        y_val: Validation labels.

    Returns:
        Path to the saved plot.
    """
    if hasattr(model, "feature_importances_"):
        logger.info("Using native feature_importances_ from %s", model_name)
        importances = np.asarray(model.feature_importances_)
        title = f"Feature Importance — {model_name}"
        return _plot_importances(feature_names, importances, title)

    logger.info("Model '%s' has no native importances. Using Permutation Importance.", model_name)
    result = permutation_importance(
        model, X_val, y_val, n_repeats=20, random_state=RANDOM_STATE, n_jobs=-1
    )
    importances = result.importances_mean
    title = f"Permutation Importance — {model_name}"
    return _plot_importances(feature_names, importances, title)
