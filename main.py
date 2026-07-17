"""
main.py
-------
Entry point for the Predictive Credit Risk Engine.

Running this file executes the complete pipeline end-to-end:
    1. Load the German Credit dataset and run full EDA (plots saved to outputs/).
    2. Clean the data (handle missing values / duplicates).
    3. Encode categorical features and scale numerical features.
    4. Split into train (70%) / validation (15%) / test (15%).
    5. Balance the training set with SMOTE.
    6. Train Logistic Regression and Decision Tree models.
    7. Evaluate both models on the test set (metrics + plots + comparison table).
    8. Plot Decision Tree and permutation feature importance.
    9. Save the best-performing model (+ scaler + feature schema) to models/.
    10. Run a sample prediction to demonstrate the saved model.

Usage
-----
    python main.py

All file paths are resolved relative to this file's location, so the
project runs correctly regardless of the terminal's working directory.
"""

import sys
import time
from pathlib import Path

# Ensure the src/ package is importable when running `python main.py`
# from the project root.
SRC_DIR = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC_DIR))

import joblib  # noqa: E402

from src.evaluation import run_full_evaluation  # noqa: E402
from src.feature_importance import (  # noqa: E402
    plot_decision_tree_importance,
    plot_permutation_importance,
)
from src.predict import predict_credit_risk  # noqa: E402
from src.preprocessing import run_preprocessing_pipeline  # noqa: E402
from src.train_models import train_all_models  # noqa: E402
from src.utils import MODEL_PATH, ensure_directories, get_logger, set_global_seed  # noqa: E402

logger = get_logger("main")


def main() -> None:
    start_time = time.time()
    ensure_directories()
    set_global_seed()

    logger.info("##################################################")
    logger.info("#      PREDICTIVE CREDIT RISK ENGINE - PIPELINE     #")
    logger.info("##################################################")

    # ---------------------------------------------------------------
    # 1-5. Preprocessing pipeline: EDA, cleaning, encoding, splitting, SMOTE
    # ---------------------------------------------------------------
    try:
        data = run_preprocessing_pipeline()
    except (FileNotFoundError, ValueError) as exc:
        logger.error("Preprocessing failed: %s", exc)
        sys.exit(1)

    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]
    scaler = data["scaler"]
    feature_columns = data["feature_columns"]

    # ---------------------------------------------------------------
    # 6. Train models
    # ---------------------------------------------------------------
    try:
        models = train_all_models(X_train, y_train)
    except Exception as exc:
        logger.error("Model training failed: %s", exc)
        sys.exit(1)

    # ---------------------------------------------------------------
    # Sanity check on the validation set (used only for a quick
    # generalization check; final model selection uses the test set).
    # ---------------------------------------------------------------
    for name, model in models.items():
        val_accuracy = model.score(X_val, y_val)
        logger.info("Validation accuracy for %s: %.4f", name, val_accuracy)

    # ---------------------------------------------------------------
    # 7. Evaluate on the test set
    # ---------------------------------------------------------------
    comparison_df, best_name, best_metrics, all_metrics = run_full_evaluation(models, X_test, y_test)

    print("\n===== MODEL COMPARISON TABLE =====")
    print(comparison_df.to_string())
    print(f"\nBest performing model (ranked by F1-Score, tie-broken by ROC-AUC): {best_name}")

    # ---------------------------------------------------------------
    # 8. Feature importance plots
    # ---------------------------------------------------------------
    tree_model = models["Decision Tree"]
    plot_decision_tree_importance(tree_model, feature_columns)
    plot_permutation_importance(models[best_name], X_test, y_test)

    # ---------------------------------------------------------------
    # 9. Persist the best model bundle
    # ---------------------------------------------------------------
    best_model = models[best_name]
    model_bundle = {
        "model": best_model,
        "model_name": best_name,
        "scaler": scaler,
        "feature_columns": feature_columns,
    }
    joblib.dump(model_bundle, MODEL_PATH)
    logger.info("Best model ('%s') saved to %s", best_name, MODEL_PATH)

    # ---------------------------------------------------------------
    # 10. Demonstrate the saved model with a sample prediction
    # ---------------------------------------------------------------
    sample_customer = {
        "checking_account_status": "A11",
        "duration_months": 24,
        "credit_history": "A32",
        "purpose": "A43",
        "credit_amount": 3500,
        "savings_account": "A61",
        "employment_since": "A73",
        "installment_rate": 3,
        "personal_status_sex": "A93",
        "other_debtors": "A101",
        "residence_since": 2,
        "property": "A121",
        "age": 35,
        "other_installment_plans": "A143",
        "housing": "A152",
        "existing_credits_count": 1,
        "job": "A173",
        "num_dependents": 1,
        "telephone": "A192",
        "foreign_worker": "A201",
    }

    try:
        outcome = predict_credit_risk(sample_customer)
        print("\n===== SAMPLE PREDICTION =====")
        print(f"Prediction : {outcome['prediction']}")
        print(f"Confidence : {outcome['confidence'] * 100:.2f}%")
    except Exception as exc:
        logger.error("Sample prediction failed: %s", exc)

    elapsed = time.time() - start_time
    logger.info("Pipeline finished successfully in %.2f seconds.", elapsed)
    print(f"\nAll outputs saved to the 'outputs/' folder and the model saved to 'models/best_model.pkl'.")
    print(f"Total pipeline runtime: {elapsed:.2f} seconds.")


if __name__ == "__main__":
    main()
