"""
train_models.py
----------------
Trains and compares three supervised learning models for diabetes risk
prediction:

    1. Support Vector Machine (SVM, RBF kernel, probability=True)
    2. Random Forest Classifier
    3. XGBoost Classifier

Each model is trained on the (SMOTE-balanced) training set, evaluated on the
validation set for model selection purposes, and the final comparison/plots
are generated on the held-out test set. The best model (by F1, tie-break
ROC-AUC) is persisted to ``models/best_model.pkl``.
"""

from __future__ import annotations

import os
from typing import Dict, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.evaluation import (
    build_comparison_table,
    compute_metrics,
    plot_confusion_matrix,
    plot_roc_curve,
    save_comparison_csv,
    select_best_model,
)
from src.feature_importance import generate_feature_importance
from src.utils import (
    BEST_MODEL_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    get_logger,
)

logger = get_logger(__name__)


def get_model_registry() -> Dict[str, object]:
    """Instantiate all candidate models with reasonable hyperparameters.

    Returns:
        Mapping of model name -> unfitted estimator instance.
    """
    return {
        "SVM": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def train_all_models(
    X_train: np.ndarray, y_train: np.ndarray
) -> Dict[str, object]:
    """Fit every model in the registry on the training data.

    Args:
        X_train: Scaled (and SMOTE-balanced) training features.
        y_train: Training labels.

    Returns:
        Mapping of model name -> fitted estimator.
    """
    models = get_model_registry()
    fitted_models = {}

    for name, model in models.items():
        logger.info("Training %s ...", name)
        model.fit(X_train, y_train)
        fitted_models[name] = model
        logger.info("%s training complete.", name)

    return fitted_models


def evaluate_all_models(
    fitted_models: Dict[str, object], X_test: np.ndarray, y_test: np.ndarray
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Evaluate every fitted model on the test set.

    Args:
        fitted_models: Mapping of model name -> fitted estimator.
        X_test: Scaled test features.
        y_test: Test labels.

    Returns:
        Tuple of:
            * results: model name -> metrics dict
            * predictions: model name -> predicted labels
            * probabilities: model name -> predicted probabilities (positive class)
    """
    results, predictions, probabilities = {}, {}, {}

    for name, model in fitted_models.items():
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = compute_metrics(y_test, y_pred, y_proba)
        results[name] = metrics
        predictions[name] = y_pred
        probabilities[name] = y_proba

        logger.info(
            "%s -> Accuracy=%.4f | Precision=%.4f | Recall=%.4f | F1=%.4f | ROC-AUC=%.4f",
            name,
            metrics["Accuracy"],
            metrics["Precision"],
            metrics["Recall"],
            metrics["F1 Score"],
            metrics["ROC-AUC"],
        )

    return results, predictions, probabilities


def run_training_pipeline(preprocessing_output: Dict[str, object]) -> Dict[str, object]:
    """Run the full training + evaluation + model-selection pipeline.

    Args:
        preprocessing_output: The dictionary returned by
            ``preprocessing.run_preprocessing_pipeline``.

    Returns:
        A dictionary summarizing the run: comparison table, best model name,
        best model instance, and paths to generated artifacts.
    """
    X_train = preprocessing_output["X_train"]
    y_train = preprocessing_output["y_train"]
    X_test = preprocessing_output["X_test"]
    y_test = preprocessing_output["y_test"]
    X_val = preprocessing_output["X_val"]
    y_val = preprocessing_output["y_val"]
    feature_names = preprocessing_output["feature_names"]

    fitted_models = train_all_models(X_train, y_train)
    results, predictions, probabilities = evaluate_all_models(fitted_models, X_test, y_test)

    comparison_df = build_comparison_table(results)
    save_comparison_csv(comparison_df)
    print("\n" + "=" * 70)
    print("MODEL COMPARISON TABLE (sorted by F1 Score, tie-break ROC-AUC)")
    print("=" * 70)
    print(comparison_df.round(4).to_string())
    print("=" * 70 + "\n")

    best_name, best_metrics = select_best_model(results)
    best_model = fitted_models[best_name]

    # Persist the best model
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(best_model, BEST_MODEL_PATH)
    logger.info("Saved best model ('%s') -> %s", best_name, BEST_MODEL_PATH)

    # Generate evaluation plots using the best model's test predictions
    plot_confusion_matrix(y_test, predictions[best_name], model_name=best_name)
    plot_roc_curve(y_test, probabilities)

    # Feature importance (native or permutation-based)
    generate_feature_importance(best_model, best_name, feature_names, X_val, y_val)

    return {
        "fitted_models": fitted_models,
        "results": results,
        "comparison_df": comparison_df,
        "best_model_name": best_name,
        "best_model": best_model,
        "best_metrics": best_metrics,
    }


if __name__ == "__main__":
    from src.preprocessing import run_preprocessing_pipeline

    prep_output = run_preprocessing_pipeline()
    train_output = run_training_pipeline(prep_output)
    logger.info("Training pipeline complete. Best model: %s", train_output["best_model_name"])
