"""
evaluation.py
-------------
Evaluates trained models on the test set and produces:
    * Accuracy, Precision, Recall, F1-Score, ROC-AUC
    * Confusion matrices (saved as PNG per model)
    * A combined ROC curve plot for all models
    * A formatted comparison table
    * Automatic selection of the best-performing model
      (ranked by F1-Score, tie-broken by ROC-AUC)
"""

from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from utils import get_logger, output_path

logger = get_logger(__name__)


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series, model_name: str) -> Dict:
    """Compute the full evaluation metric suite for a single model.

    Returns a dictionary of metrics plus the raw predictions/probabilities,
    so downstream functions (plots, comparison table) can reuse them
    without recomputing predictions.
    """
    y_pred = model.predict(X_test)

    # predict_proba is available for both LogisticRegression and
    # DecisionTreeClassifier, so ROC-AUC can always be computed here.
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model_name": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "y_pred": y_pred,
        "y_proba": y_proba,
        "classification_report": classification_report(
            y_test, y_pred, target_names=["Bad Risk", "Good Risk"], zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
    }

    logger.info("---- %s Evaluation ----", model_name)
    logger.info(
        "Accuracy: %.4f | Precision: %.4f | Recall: %.4f | F1: %.4f | ROC-AUC: %.4f",
        metrics["accuracy"], metrics["precision"], metrics["recall"],
        metrics["f1_score"], metrics["roc_auc"],
    )
    logger.info("Classification Report:\n%s", metrics["classification_report"])

    return metrics


def plot_confusion_matrix(metrics: Dict, filename: str) -> None:
    """Save a confusion matrix heatmap for a single model."""
    cm = metrics["confusion_matrix"]
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Bad Risk", "Good Risk"])

    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=True)
    ax.set_title(f"Confusion Matrix - {metrics['model_name']}")
    plt.tight_layout()
    plt.savefig(output_path(filename), dpi=150)
    plt.close()
    logger.info("Saved %s", filename)


def plot_roc_curves(all_metrics: Dict[str, Dict], y_test: pd.Series, filename: str = "roc_curve.png") -> None:
    """Save a single ROC curve plot comparing every trained model."""
    plt.figure(figsize=(7, 6))
    for model_name, metrics in all_metrics.items():
        fpr, tpr, _ = roc_curve(y_test, metrics["y_proba"])
        plt.plot(fpr, tpr, label=f"{model_name} (AUC = {metrics['roc_auc']:.3f})", linewidth=2)

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path(filename), dpi=150)
    plt.close()
    logger.info("Saved %s", filename)


def build_comparison_table(all_metrics: Dict[str, Dict]) -> pd.DataFrame:
    """Build a tidy comparison DataFrame across all evaluated models."""
    rows = []
    for model_name, metrics in all_metrics.items():
        rows.append(
            {
                "Model": model_name,
                "Accuracy": round(metrics["accuracy"], 4),
                "Precision": round(metrics["precision"], 4),
                "Recall": round(metrics["recall"], 4),
                "F1-Score": round(metrics["f1_score"], 4),
                "ROC-AUC": round(metrics["roc_auc"], 4),
            }
        )
    comparison_df = pd.DataFrame(rows).set_index("Model")
    return comparison_df


def select_best_model(all_metrics: Dict[str, Dict]) -> Tuple[str, Dict]:
    """Select the best model, ranked primarily by F1-Score and tie-broken by ROC-AUC."""
    best_name = max(
        all_metrics,
        key=lambda name: (all_metrics[name]["f1_score"], all_metrics[name]["roc_auc"]),
    )
    logger.info("Best performing model selected: %s", best_name)
    return best_name, all_metrics[best_name]


def run_full_evaluation(models: Dict[str, object], X_test: pd.DataFrame, y_test: pd.Series):
    """Evaluate every model, save all plots, print the comparison table,
    and return the best model along with its metrics.
    """
    all_metrics = {}
    for model_name, model in models.items():
        metrics = evaluate_model(model, X_test, y_test, model_name)
        all_metrics[model_name] = metrics

        safe_name = model_name.lower().replace(" ", "_")
        plot_confusion_matrix(metrics, f"confusion_matrix_{safe_name}.png")

    plot_roc_curves(all_metrics, y_test)

    comparison_df = build_comparison_table(all_metrics)
    logger.info("===== Model Comparison Table =====\n%s", comparison_df.to_string())

    best_name, best_metrics = select_best_model(all_metrics)

    return comparison_df, best_name, best_metrics, all_metrics
