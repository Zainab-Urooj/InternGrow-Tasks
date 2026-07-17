"""
preprocessing.py
-----------------
Data loading, exploratory data analysis (EDA), cleaning, encoding,
scaling, and train/validation/test splitting for the
Predictive Credit Risk Engine.

The dataset used is the original UCI Statlog German Credit Data
(20 attributes + target). The raw file uses the coded German Credit
attribute values (e.g. "A11", "A34") which are documented in the
official Statlog dataset description. The target column "class" is
1 = Good Credit Risk and 2 = Bad Credit Risk.
"""

from typing import Tuple

import matplotlib

matplotlib.use("Agg")  # non-interactive backend suitable for script execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from utils import RANDOM_STATE, RAW_DATA_PATH, get_logger, output_path

sns.set_theme(style="whitegrid")
logger = get_logger(__name__)

# Numerical columns in the German Credit dataset (7 numerical attributes).
NUMERICAL_COLUMNS = [
    "duration_months",
    "credit_amount",
    "installment_rate",
    "residence_since",
    "age",
    "existing_credits_count",
    "num_dependents",
]

TARGET_COLUMN = "class"


def load_dataset(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the German Credit dataset from disk.

    Parameters
    ----------
    path : str
        Path to the CSV file. Defaults to the project's data/ folder.

    Returns
    -------
    pd.DataFrame
        The raw dataset with its original column names.

    Raises
    ------
    FileNotFoundError
        If the dataset cannot be found at the given path.
    ValueError
        If the required target column ("class") is missing, since the
        rest of the pipeline cannot proceed without a real label.
    """
    try:
        df = pd.read_csv(path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Could not find the dataset at '{path}'. "
            "Make sure 'german_credit.csv' is present inside the data/ folder."
        ) from exc

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Expected target column '{TARGET_COLUMN}' was not found in the "
            f"dataset. Columns found: {list(df.columns)}"
        )

    logger.info("Dataset loaded successfully from %s", path)
    return df


def run_eda(df: pd.DataFrame) -> None:
    """Run a complete Exploratory Data Analysis and save all plots.

    This function performs and logs:
        * Dataset shape, dtypes, missing values, duplicates
        * Statistical summary
        * Target class distribution
        * Correlation heatmap (numerical features)
        * Histograms of numerical features
        * Boxplots of numerical features

    All plots are saved as PNG files inside outputs/.
    """
    logger.info("===== Exploratory Data Analysis =====")
    logger.info("Dataset shape: %s", df.shape)
    logger.info("Column names: %s", list(df.columns))

    logger.info("Dataset info:")
    buffer = []
    df.info(buf=type("Buf", (), {"write": lambda self, x: buffer.append(x)})())
    logger.info("\n%s", "".join(buffer))

    logger.info("Data types:\n%s", df.dtypes)

    missing = df.isnull().sum()
    logger.info("Missing values per column:\n%s", missing[missing > 0] if missing.sum() else "No missing values found.")

    duplicate_count = df.duplicated().sum()
    logger.info("Number of duplicate rows: %d", duplicate_count)

    logger.info("Statistical summary (numerical columns):\n%s", df[NUMERICAL_COLUMNS].describe())

    class_counts = df[TARGET_COLUMN].value_counts()
    logger.info("Target class distribution (1=Good, 2=Bad):\n%s", class_counts)

    # ---- Plot: Class distribution ----
    plt.figure(figsize=(6, 5))
    labels = {1: "Good Risk", 2: "Bad Risk"}
    plot_df = df[TARGET_COLUMN].map(labels)
    sns.countplot(x=plot_df, hue=plot_df, palette="viridis", legend=False)
    plt.title("Target Class Distribution")
    plt.xlabel("Credit Risk")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_path("class_distribution.png"), dpi=150)
    plt.close()
    logger.info("Saved class_distribution.png")

    # ---- Plot: Correlation heatmap ----
    plt.figure(figsize=(9, 7))
    corr = df[NUMERICAL_COLUMNS + [TARGET_COLUMN]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True)
    plt.title("Correlation Heatmap (Numerical Features)")
    plt.tight_layout()
    plt.savefig(output_path("correlation_heatmap.png"), dpi=150)
    plt.close()
    logger.info("Saved correlation_heatmap.png")

    # ---- Plot: Histograms ----
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    axes = axes.flatten()
    for idx, col in enumerate(NUMERICAL_COLUMNS):
        sns.histplot(df[col], kde=True, ax=axes[idx], color="steelblue")
        axes[idx].set_title(f"Distribution of {col}")
    for idx in range(len(NUMERICAL_COLUMNS), len(axes)):
        fig.delaxes(axes[idx])
    plt.tight_layout()
    plt.savefig(output_path("histograms.png"), dpi=150)
    plt.close()
    logger.info("Saved histograms.png")

    # ---- Plot: Boxplots ----
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    axes = axes.flatten()
    for idx, col in enumerate(NUMERICAL_COLUMNS):
        sns.boxplot(y=df[col], ax=axes[idx], color="darkorange")
        axes[idx].set_title(f"Boxplot of {col}")
    for idx in range(len(NUMERICAL_COLUMNS), len(axes)):
        fig.delaxes(axes[idx])
    plt.tight_layout()
    plt.savefig(output_path("boxplots.png"), dpi=150)
    plt.close()
    logger.info("Saved boxplots.png")

    logger.info("===== EDA complete =====")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values and remove duplicate rows.

    The raw Statlog dataset has no missing values by construction, but
    this function is defensive so the pipeline remains robust if a
    different export of the dataset (with nulls) is supplied.
    """
    df = df.copy()

    missing_before = df.isnull().sum().sum()
    if missing_before > 0:
        logger.warning("Found %d missing values. Imputing numerical columns with median "
                        "and categorical columns with mode.", missing_before)
        for col in df.columns:
            if df[col].isnull().any():
                if col in NUMERICAL_COLUMNS:
                    df[col] = df[col].fillna(df[col].median())
                else:
                    df[col] = df[col].fillna(df[col].mode().iloc[0])
    else:
        logger.info("No missing values detected.")

    duplicates_before = df.duplicated().sum()
    if duplicates_before > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        logger.info("Removed %d duplicate rows.", duplicates_before)
    else:
        logger.info("No duplicate rows detected.")

    return df


def encode_and_scale(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, StandardScaler]:
    """Encode categorical variables, scale numerical features, and map the target.

    Steps
    -----
    1. Map the target: class 1 -> 1 (Good), class 2 -> 0 (Bad).
    2. One-Hot Encode all categorical (object-typed) feature columns.
    3. Scale all numerical feature columns with StandardScaler.

    Returns
    -------
    X : pd.DataFrame
        Fully encoded and scaled feature matrix.
    y : pd.Series
        Binary target vector (1 = Good, 0 = Bad).
    scaler : StandardScaler
        The fitted scaler, returned so it can be reused at inference time.
    """
    df = df.copy()

    # Map target: Class 1 = Good (1), Class 2 = Bad (0)
    y = df[TARGET_COLUMN].map({1: 1, 2: 0})
    if y.isnull().any():
        raise ValueError("Unexpected values found in the 'class' column; expected only 1 or 2.")

    X = df.drop(columns=[TARGET_COLUMN])

    categorical_columns = [c for c in X.columns if c not in NUMERICAL_COLUMNS]
    X = pd.get_dummies(X, columns=categorical_columns, drop_first=True)

    scaler = StandardScaler()
    X[NUMERICAL_COLUMNS] = scaler.fit_transform(X[NUMERICAL_COLUMNS])

    logger.info("Encoding complete. Final feature matrix shape: %s", X.shape)
    return X, y, scaler


def split_data(
    X: pd.DataFrame, y: pd.Series
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Split data into 70% train, 15% validation, and 15% test sets (stratified)."""
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE, stratify=y_temp
    )

    logger.info(
        "Split sizes -> train: %d (%.1f%%), val: %d (%.1f%%), test: %d (%.1f%%)",
        len(X_train), 100 * len(X_train) / len(X),
        len(X_val), 100 * len(X_val) / len(X),
        len(X_test), 100 * len(X_test) / len(X),
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def apply_smote(X_train: pd.DataFrame, y_train: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
    """Apply SMOTE oversampling to the training set only.

    Class imbalance (700 Good vs 300 Bad in the full dataset) can bias
    classifiers toward the majority class. SMOTE synthesizes new
    minority-class samples so the training data is balanced. It must
    only be applied to the training split to avoid leaking synthetic
    information into validation/test evaluation.
    """
    logger.info("Class distribution before SMOTE: %s", dict(y_train.value_counts()))
    smote = SMOTE(random_state=RANDOM_STATE)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    logger.info("Class distribution after SMOTE: %s", dict(pd.Series(y_resampled).value_counts()))
    return X_resampled, y_resampled


def run_preprocessing_pipeline(path: str = RAW_DATA_PATH):
    """Convenience function that runs the full preprocessing pipeline end-to-end."""
    df = load_dataset(path)
    run_eda(df)
    df_clean = clean_data(df)
    X, y, scaler = encode_and_scale(df_clean)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    X_train_res, y_train_res = apply_smote(X_train, y_train)

    return {
        "X_train": X_train_res,
        "y_train": y_train_res,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "scaler": scaler,
        "feature_columns": X.columns.tolist(),
    }
