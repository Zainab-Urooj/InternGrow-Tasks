"""
main.py
-------
Entry point for the Clinical Disease Diagnostics Engine.

Running this script executes the full pipeline end to end:
    1. Load & preprocess the diabetes dataset.
    2. Run exploratory data analysis (saves plots to outputs/).
    3. Train SVM, Random Forest, and XGBoost models.
    4. Evaluate and compare all models on the held-out test set.
    5. Automatically select and persist the best-performing model.
    6. Generate feature importance / permutation importance plots.

Usage:
    python main.py
"""

from __future__ import annotations

import sys

from src.eda import run_full_eda
from src.preprocessing import run_preprocessing_pipeline
from src.train_models import run_training_pipeline
from src.utils import ensure_dirs, get_logger

logger = get_logger(__name__)


def main() -> None:
    """Run the complete ML pipeline."""
    logger.info("=" * 70)
    logger.info("Starting Clinical Disease Diagnostics Engine pipeline")
    logger.info("=" * 70)

    ensure_dirs()

    # 1. Preprocessing
    logger.info("Step 1/3: Preprocessing data...")
    prep_output = run_preprocessing_pipeline()

    # 2. EDA
    logger.info("Step 2/3: Running exploratory data analysis...")
    run_full_eda(prep_output["df_clean"], prep_output["numerical_cols"])

    # 3. Training, evaluation, model selection
    logger.info("Step 3/3: Training and evaluating models...")
    train_output = run_training_pipeline(prep_output)

    logger.info("=" * 70)
    logger.info("Pipeline complete!")
    logger.info("Best model: %s", train_output["best_model_name"])
    logger.info("Metrics: %s", train_output["best_metrics"])
    logger.info("Artifacts saved in: models/ and outputs/")
    logger.info("Launch the dashboard with: streamlit run streamlit_app.py")
    logger.info("=" * 70)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        logger.exception("Pipeline failed: %s", exc)
        sys.exit(1)
