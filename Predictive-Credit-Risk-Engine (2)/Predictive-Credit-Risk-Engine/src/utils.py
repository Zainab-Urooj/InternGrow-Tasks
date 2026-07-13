"""
utils.py
--------
Shared utilities for the Predictive Credit Risk Engine.

This module centralizes:
    * Project-wide file paths (relative to the project root, so the
      project works regardless of the current working directory it is
      launched from inside VS Code).
    * Logging configuration used by every other module.
    * Small helper functions (directory creation, seed control) that
      are reused across the pipeline.

Keeping this logic in one place avoids duplicating path/logging code
in every script and makes the project easier to maintain.
"""

import logging
import os
import random
import sys

import numpy as np

# --------------------------------------------------------------------------
# Project paths (all relative to this file's location -> project root)
# --------------------------------------------------------------------------
# src/utils.py -> parents[1] is the project root (Predictive-Credit-Risk-Engine/)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")

RAW_DATA_PATH = os.path.join(DATA_DIR, "german_credit.csv")
MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")

RANDOM_STATE = 42


def ensure_directories() -> None:
    """Create the data/models/outputs directories if they do not exist.

    This makes the project resilient to being cloned fresh from a
    repository where empty folders (data/models/outputs) may not be
    tracked by version control.
    """
    for directory in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR):
        os.makedirs(directory, exist_ok=True)


def set_global_seed(seed: int = RANDOM_STATE) -> None:
    """Fix random seeds across libraries for reproducible results."""
    random.seed(seed)
    np.random.seed(seed)


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger that writes to stdout.

    Using a shared logger factory keeps log formatting consistent
    across preprocessing, training, evaluation, and prediction modules.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:  # avoid duplicate handlers on re-import
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def output_path(filename: str) -> str:
    """Build an absolute path for a file inside the outputs/ directory."""
    return os.path.join(OUTPUTS_DIR, filename)


def model_path(filename: str = "best_model.pkl") -> str:
    """Build an absolute path for a file inside the models/ directory."""
    return os.path.join(MODELS_DIR, filename)
