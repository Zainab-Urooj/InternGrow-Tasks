"""
utils.py
--------
Shared utility functions, logging configuration, and project-wide constants
for the Clinical Disease Diagnostics Engine.

This module centralizes:
    * Logging setup (console + file handler)
    * Path constants used across the project
    * Small reusable helper functions (directory creation, risk categorization, etc.)

Author: Clinical Disease Diagnostics Engine Team
"""

import logging
import os
from typing import Tuple

# --------------------------------------------------------------------------- #
# Project-wide path constants
# --------------------------------------------------------------------------- #
PROJECT_ROOT: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR: str = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR: str = os.path.join(PROJECT_ROOT, "models")
OUTPUTS_DIR: str = os.path.join(PROJECT_ROOT, "outputs")

DATA_PATH: str = os.path.join(DATA_DIR, "diabetes.csv")
BEST_MODEL_PATH: str = os.path.join(MODELS_DIR, "best_model.pkl")
SCALER_PATH: str = os.path.join(MODELS_DIR, "scaler.pkl")
ENCODERS_PATH: str = os.path.join(MODELS_DIR, "encoders.pkl")
METADATA_PATH: str = os.path.join(MODELS_DIR, "metadata.pkl")

TARGET_COLUMN: str = "Outcome"

# Columns in the Pima-style diabetes dataset where a value of 0 is not
# physiologically plausible and therefore represents a missing value.
ZERO_AS_MISSING_COLUMNS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

RANDOM_STATE: int = 42


def ensure_dirs() -> None:
    """Create the standard project directories if they do not already exist."""
    for directory in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR):
        os.makedirs(directory, exist_ok=True)


def get_logger(name: str, log_file: str = "pipeline.log") -> logging.Logger:
    """
    Create (or retrieve) a configured logger that writes to both the console
    and a rotating log file stored in the project root.

    Args:
        name: Name of the logger, typically ``__name__`` of the calling module.
        log_file: File name of the log file (stored at project root).

    Returns:
        A configured ``logging.Logger`` instance.
    """
    logger = logging.getLogger(name)

    if not logger.handlers:  # avoid duplicate handlers on repeated imports
        logger.setLevel(logging.INFO)

        formatter = logging.Formatter(
            fmt="%(asctime)s | %(name)-25s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        try:
            file_handler = logging.FileHandler(
                os.path.join(PROJECT_ROOT, log_file)
            )
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except OSError:
            # If the file system is read-only or unavailable, fall back to
            # console-only logging without raising an exception.
            pass

    return logger


def risk_category(probability: float) -> Tuple[str, str]:
    """
    Map a predicted probability (0-1) to a human-readable risk category.

    Args:
        probability: Predicted probability of the positive class (disease present),
            expressed as a float between 0 and 1.

    Returns:
        A tuple of ``(risk_label, color_hex)`` where ``color_hex`` can be used
        directly for UI badges.
    """
    pct = probability * 100

    if pct <= 30:
        return "Low Risk", "#2ecc71"       # green
    elif pct <= 70:
        return "Moderate Risk", "#f39c12"  # amber
    else:
        return "High Risk", "#e74c3c"      # red
