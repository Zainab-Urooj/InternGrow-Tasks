"""
feature_importance.py
----------------------
Generates and saves two feature importance visualizations:
    1. Decision Tree built-in feature importance (Gini-based).
    2. Permutation importance (model-agnostic), computed on the best
       model using the held-out test set.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.tree import DecisionTreeClassifier

from utils import RANDOM_STATE, get_logger, output_path

logger = get_logger(__name__)

TOP_N_FEATURES = 15


def plot_decision_tree_importance(
    tree_model: DecisionTreeClassifier,
    feature_names,
    filename: str = "feature_importance.png",
) -> pd.Series:
    """Plot and save the Decision Tree's built-in (Gini) feature importances."""
    importances = pd.Series(tree_model.feature_importances_, index=feature_names)
    importances = importances.sort_values(ascending=False).head(TOP_N_FEATURES)

    plt.figure(figsize=(9, 7))
    importances.sort_values().plot(kind="barh", color="teal")
    plt.title("Decision Tree Feature Importance (Top Features)")
    plt.xlabel("Importance (Gini-based)")
    plt.tight_layout()
    plt.savefig(output_path(filename), dpi=150)
    plt.close()
    logger.info("Saved %s", filename)

    return importances


def plot_permutation_importance(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    filename: str = "permutation_importance.png",
) -> pd.Series:
    """Compute, plot, and save permutation feature importance for any fitted model.

    Permutation importance measures how much a metric (accuracy, by
    default via scikit-learn) degrades when a single feature's values
    are randomly shuffled. It is model-agnostic, which makes it a
    useful cross-check against the Decision Tree's built-in importances.
    """
    logger.info("Computing permutation importance (this may take a moment)...")
    result = permutation_importance(
        model, X_test, y_test, n_repeats=20, random_state=RANDOM_STATE, n_jobs=-1
    )
    importances = pd.Series(result.importances_mean, index=X_test.columns)
    importances = importances.sort_values(ascending=False).head(TOP_N_FEATURES)

    plt.figure(figsize=(9, 7))
    importances.sort_values().plot(kind="barh", color="darkorange")
    plt.title("Permutation Feature Importance (Top Features)")
    plt.xlabel("Mean Decrease in Accuracy")
    plt.tight_layout()
    plt.savefig(output_path(filename), dpi=150)
    plt.close()
    logger.info("Saved %s", filename)

    return importances
