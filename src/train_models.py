"""
train_models.py
----------------
Trains the classification models used to predict credit risk:
    * Logistic Regression
    * Decision Tree Classifier

Both models are trained on the SMOTE-balanced training set produced by
preprocessing.py.
"""

from typing import Dict

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from utils import RANDOM_STATE, get_logger

logger = get_logger(__name__)


def train_logistic_regression(X_train: pd.DataFrame, y_train: pd.Series) -> LogisticRegression:
    """Train a Logistic Regression classifier.

    max_iter is increased above the scikit-learn default (100) because
    the one-hot encoded feature space is wide enough that the default
    iteration budget can fail to converge.
    """
    logger.info("Training Logistic Regression model...")
    model = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
        class_weight=None,  # class balance is already handled via SMOTE
    )
    model.fit(X_train, y_train)
    logger.info("Logistic Regression training complete.")
    return model


def train_decision_tree(X_train: pd.DataFrame, y_train: pd.Series) -> DecisionTreeClassifier:
    """Train a Decision Tree classifier.

    max_depth is capped to reduce overfitting on a relatively small
    (1000-row) dataset, which is a common failure mode for
    unconstrained decision trees.
    """
    logger.info("Training Decision Tree model...")
    model = DecisionTreeClassifier(
        max_depth=6,
        min_samples_leaf=10,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    logger.info("Decision Tree training complete.")
    return model


def train_all_models(X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, object]:
    """Train every model in the project and return them keyed by name."""
    try:
        models = {
            "Logistic Regression": train_logistic_regression(X_train, y_train),
            "Decision Tree": train_decision_tree(X_train, y_train),
        }
    except Exception as exc:
        logger.error("Model training failed: %s", exc)
        raise
    return models
