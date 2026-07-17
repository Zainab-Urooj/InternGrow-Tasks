"""
preprocessing.py
-----------------
Handles all data preprocessing for the Clinical Disease Diagnostics Engine:

    * Automatic detection of missing values, duplicates, numerical and
      categorical columns.
    * Missing value imputation.
    * Duplicate removal.
    * Categorical encoding (Label Encoding / One-Hot Encoding).
    * Feature scaling.
    * Train / Validation / Test split (70 / 15 / 15).
    * SMOTE oversampling on the training split only, when the target is
      imbalanced.

The module is dataset-agnostic where possible: it inspects the incoming
dataframe and adapts encoding/scaling to whatever numerical and categorical
columns it finds, while still applying the diabetes-specific "zero as
missing" rule for known physiological columns.
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.utils import (
    DATA_PATH,
    ENCODERS_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
    ZERO_AS_MISSING_COLUMNS,
    get_logger,
)

logger = get_logger(__name__)


def load_dataset(path: str = DATA_PATH) -> pd.DataFrame:
    """Load the raw dataset from disk.

    Args:
        path: Path to the CSV file.

    Returns:
        The raw dataframe.
    """
    logger.info("Loading dataset from %s", path)
    df = pd.read_csv(path)
    logger.info("Dataset loaded with shape %s", df.shape)
    return df


def detect_column_types(
    df: pd.DataFrame, target_column: str = TARGET_COLUMN
) -> Tuple[List[str], List[str]]:
    """Automatically detect numerical and categorical feature columns.

    Args:
        df: Input dataframe (including the target column).
        target_column: Name of the target/label column to exclude.

    Returns:
        A tuple ``(numerical_columns, categorical_columns)``.
    """
    feature_df = df.drop(columns=[target_column], errors="ignore")

    categorical_columns = feature_df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()
    numerical_columns = feature_df.select_dtypes(
        include=["int64", "float64", "int32", "float32"]
    ).columns.tolist()

    logger.info("Detected numerical columns: %s", numerical_columns)
    logger.info("Detected categorical columns: %s", categorical_columns)

    return numerical_columns, categorical_columns


def report_data_quality(df: pd.DataFrame) -> Dict[str, object]:
    """Log and return a summary of missing values and duplicate rows.

    Args:
        df: Input dataframe.

    Returns:
        Dictionary summarizing missing value counts and duplicate row count.
    """
    missing = df.isnull().sum()
    duplicates = int(df.duplicated().sum())

    logger.info("Missing values per column:\n%s", missing.to_string())
    logger.info("Number of duplicate rows: %d", duplicates)

    return {"missing_values": missing.to_dict(), "duplicates": duplicates}


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw dataframe.

    Steps performed:
        1. Replace physiologically-impossible zeros (in known columns) with NaN.
        2. Impute missing numerical values with the column median.
        3. Drop duplicate rows.

    Args:
        df: Raw input dataframe.

    Returns:
        Cleaned dataframe.
    """
    df = df.copy()

    # Treat impossible zeros as missing values for the relevant columns only.
    zero_missing_cols = [c for c in ZERO_AS_MISSING_COLUMNS if c in df.columns]
    if zero_missing_cols:
        logger.info(
            "Treating zero values as missing for columns: %s", zero_missing_cols
        )
        df[zero_missing_cols] = df[zero_missing_cols].replace(0, np.nan)

    # Impute numerical missing values with the median (robust to outliers).
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
    for col in numeric_cols:
        if df[col].isnull().any():
            median_value = df[col].median()
            df[col] = df[col].fillna(median_value)
            logger.info("Imputed missing values in '%s' with median=%.3f", col, median_value)

    # Impute categorical missing values with the mode.
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns
    for col in categorical_cols:
        if df[col].isnull().any():
            mode_value = df[col].mode().iloc[0]
            df[col] = df[col].fillna(mode_value)
            logger.info("Imputed missing values in '%s' with mode='%s'", col, mode_value)

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(df)
    if removed:
        logger.info("Removed %d duplicate rows", removed)

    return df


def encode_categorical(
    df: pd.DataFrame, categorical_columns: List[str]
) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder]]:
    """Encode categorical columns using Label Encoding.

    Label Encoding is used (rather than One-Hot) to keep the feature space
    stable and simple for the Streamlit input widgets; for the diabetes
    dataset there are no categorical columns, but this keeps the pipeline
    generic for other clinical datasets.

    Args:
        df: Cleaned dataframe.
        categorical_columns: List of categorical column names to encode.

    Returns:
        A tuple of ``(encoded_dataframe, encoders_dict)``.
    """
    df = df.copy()
    encoders: Dict[str, LabelEncoder] = {}

    for col in categorical_columns:
        encoder = LabelEncoder()
        df[col] = encoder.fit_transform(df[col].astype(str))
        encoders[col] = encoder
        logger.info("Label-encoded column '%s' -> classes: %s", col, list(encoder.classes_))

    return df, encoders


def split_data(
    df: pd.DataFrame, target_column: str = TARGET_COLUMN
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Split the dataframe into 70% train, 15% validation, and 15% test sets.

    Stratification on the target is used to preserve class balance across
    splits.

    Args:
        df: Fully cleaned and encoded dataframe.
        target_column: Name of the target column.

    Returns:
        ``(X_train, X_val, X_test, y_train, y_val, y_test)``
    """
    X = df.drop(columns=[target_column])
    y = df[target_column]

    # First split off the test set (15%)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_STATE, stratify=y
    )

    # Split remaining 85% into train (70% overall) and validation (15% overall)
    # 0.15 / 0.85 ≈ 0.1765 of the remaining data becomes validation.
    val_ratio = 0.15 / 0.85
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, random_state=RANDOM_STATE, stratify=y_temp
    )

    logger.info(
        "Split sizes -> train: %d, val: %d, test: %d", len(X_train), len(X_val), len(X_test)
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def scale_features(
    X_train: pd.DataFrame, X_val: pd.DataFrame, X_test: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Fit a StandardScaler on the training data and apply it to all splits.

    Args:
        X_train: Training features.
        X_val: Validation features.
        X_test: Test features.

    Returns:
        Scaled ``(X_train, X_val, X_test)`` arrays plus the fitted scaler.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    logger.info("Feature scaling complete using StandardScaler")

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


def balance_with_smote(
    X_train: np.ndarray, y_train: pd.Series, imbalance_threshold: float = 0.35
) -> Tuple[np.ndarray, pd.Series]:
    """Apply SMOTE oversampling to the training data only, if imbalanced.

    Args:
        X_train: Scaled training features.
        y_train: Training labels.
        imbalance_threshold: If the minority class proportion is below this
            threshold, SMOTE is applied.

    Returns:
        Possibly-resampled ``(X_train, y_train)``.
    """
    class_counts = y_train.value_counts(normalize=True)
    minority_ratio = class_counts.min()

    if minority_ratio < imbalance_threshold:
        logger.info(
            "Class imbalance detected (minority ratio=%.2f). Applying SMOTE.",
            minority_ratio,
        )
        smote = SMOTE(random_state=RANDOM_STATE)
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
        logger.info(
            "Post-SMOTE class distribution: %s",
            pd.Series(y_resampled).value_counts().to_dict(),
        )
        return X_resampled, y_resampled

    logger.info(
        "Class balance acceptable (minority ratio=%.2f). Skipping SMOTE.", minority_ratio
    )
    return X_train, y_train


def save_artifacts(
    scaler: StandardScaler, encoders: Dict[str, LabelEncoder], feature_names: List[str]
) -> None:
    """Persist the scaler, encoders, and feature-name metadata to disk.

    Args:
        scaler: Fitted StandardScaler.
        encoders: Dictionary of fitted LabelEncoders (may be empty).
        feature_names: Ordered list of feature column names used for training.
    """
    from src.utils import MODELS_DIR, SCALER_PATH

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(encoders, ENCODERS_PATH)
    joblib.dump(feature_names, os.path.join(MODELS_DIR, "feature_names.pkl"))
    logger.info("Saved scaler -> %s", SCALER_PATH)
    logger.info("Saved encoders -> %s", ENCODERS_PATH)


def run_preprocessing_pipeline(
    path: str = DATA_PATH,
) -> Dict[str, object]:
    """Execute the full preprocessing pipeline end to end.

    Args:
        path: Path to the raw CSV dataset.

    Returns:
        A dictionary bundling every artifact downstream code needs:
        cleaned dataframe, splits (raw and scaled), scaler, encoders,
        feature names, and data-quality report.
    """
    df_raw = load_dataset(path)
    quality_report = report_data_quality(df_raw)

    df_clean = clean_data(df_raw)
    numerical_cols, categorical_cols = detect_column_types(df_clean)
    df_encoded, encoders = encode_categorical(df_clean, categorical_cols)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df_encoded)
    feature_names = X_train.columns.tolist()

    X_train_scaled, X_val_scaled, X_test_scaled, scaler = scale_features(
        X_train, X_val, X_test
    )

    X_train_final, y_train_final = balance_with_smote(X_train_scaled, y_train)

    save_artifacts(scaler, encoders, feature_names)

    return {
        "df_raw": df_raw,
        "df_clean": df_clean,
        "quality_report": quality_report,
        "numerical_cols": numerical_cols,
        "categorical_cols": categorical_cols,
        "feature_names": feature_names,
        "X_train": X_train_final,
        "y_train": y_train_final,
        "X_val": X_val_scaled,
        "y_val": y_val,
        "X_test": X_test_scaled,
        "y_test": y_test,
        "scaler": scaler,
        "encoders": encoders,
    }


if __name__ == "__main__":
    results = run_preprocessing_pipeline()
    logger.info("Preprocessing pipeline complete.")
