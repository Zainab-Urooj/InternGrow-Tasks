"""
predict.py
----------
Loads the saved best-performing model bundle (model + scaler + feature
schema) and exposes a function to predict whether a new customer is a
Good Credit Risk or a Bad Credit Risk.

This module can be:
    * Imported and used programmatically via `predict_credit_risk(...)`.
    * Run directly (`python src/predict.py`) to see a worked example
      prediction using a sample customer profile.
"""

import os
import sys
from typing import Dict

import joblib
import pandas as pd

# Allow running this file directly (e.g. `python src/predict.py`) as well
# as importing it as part of the `src` package from main.py.
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocessing import NUMERICAL_COLUMNS  # noqa: E402
from utils import MODEL_PATH, get_logger  # noqa: E402

logger = get_logger(__name__)


def load_model_bundle(path: str = MODEL_PATH) -> Dict:
    """Load the persisted model bundle from disk.

    The bundle is a dictionary containing everything needed to score
    new, raw customer records: the trained model, the fitted scaler,
    the exact one-hot-encoded feature column order used at training
    time, and the model's name.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No trained model found at '{path}'. Run 'python main.py' first "
            "to train and save the best model."
        )
    bundle = joblib.load(path)
    required_keys = {"model", "scaler", "feature_columns"}
    if not required_keys.issubset(bundle.keys()):
        raise ValueError(f"Model bundle is missing required keys: {required_keys - bundle.keys()}")
    return bundle


def _prepare_customer_row(customer: Dict, feature_columns, scaler) -> pd.DataFrame:
    """Transform a single raw customer dict into the exact encoded/scaled
    feature format the model was trained on.
    """
    raw_df = pd.DataFrame([customer])

    categorical_columns = [c for c in raw_df.columns if c not in NUMERICAL_COLUMNS]
    encoded = pd.get_dummies(raw_df, columns=categorical_columns, drop_first=True)

    # Align to the training-time feature schema: add any missing
    # one-hot columns as 0, drop any unexpected ones, and preserve order.
    encoded = encoded.reindex(columns=feature_columns, fill_value=0)

    missing_numeric = [c for c in NUMERICAL_COLUMNS if c not in raw_df.columns]
    if missing_numeric:
        raise ValueError(f"Missing required numerical fields for prediction: {missing_numeric}")

    encoded[NUMERICAL_COLUMNS] = scaler.transform(raw_df[NUMERICAL_COLUMNS])
    return encoded


def predict_credit_risk(customer: Dict, model_path: str = MODEL_PATH) -> Dict:
    """Predict whether a customer is a Good or Bad Credit Risk.

    Parameters
    ----------
    customer : dict
        Raw customer attributes using the same field names and coded
        categorical values as the original dataset, for example::

            {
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
    model_path : str
        Path to the saved model bundle (.pkl file).

    Returns
    -------
    dict
        {
            "prediction": "Good Credit Risk" | "Bad Credit Risk",
            "confidence": float (probability of the predicted class),
            "probability_good": float,
            "probability_bad": float,
        }

    Raises
    ------
    FileNotFoundError
        If no trained model bundle exists yet.
    ValueError
        If the customer dict is missing required fields.
    """
    try:
        bundle = load_model_bundle(model_path)
        model = bundle["model"]
        scaler = bundle["scaler"]
        feature_columns = bundle["feature_columns"]

        encoded_row = _prepare_customer_row(customer, feature_columns, scaler)

        probability_good = float(model.predict_proba(encoded_row)[0, 1])
        probability_bad = 1.0 - probability_good
        prediction_label = "Good Credit Risk" if probability_good >= 0.5 else "Bad Credit Risk"
        confidence = probability_good if probability_good >= 0.5 else probability_bad

        result = {
            "prediction": prediction_label,
            "confidence": round(confidence, 4),
            "probability_good": round(probability_good, 4),
            "probability_bad": round(probability_bad, 4),
        }
        logger.info("Prediction result: %s", result)
        return result

    except Exception as exc:
        logger.error("Prediction failed: %s", exc)
        raise


if __name__ == "__main__":
    # Worked example: a hypothetical customer profile.
    sample_customer = {
        "checking_account_status": "A11",   # < 0 DM
        "duration_months": 24,
        "credit_history": "A32",            # existing credits paid back duly
        "purpose": "A43",                   # radio/television
        "credit_amount": 3500,
        "savings_account": "A61",           # < 100 DM
        "employment_since": "A73",          # 1 <= ... < 4 years
        "installment_rate": 3,
        "personal_status_sex": "A93",       # male : single
        "other_debtors": "A101",            # none
        "residence_since": 2,
        "property": "A121",                 # real estate
        "age": 35,
        "other_installment_plans": "A143",  # none
        "housing": "A152",                  # own
        "existing_credits_count": 1,
        "job": "A173",                      # skilled employee
        "num_dependents": 1,
        "telephone": "A192",                # yes
        "foreign_worker": "A201",           # yes
    }

    print("\nRunning a sample prediction using an example customer profile...\n")
    outcome = predict_credit_risk(sample_customer)
    print(f"Prediction : {outcome['prediction']}")
    print(f"Confidence : {outcome['confidence'] * 100:.2f}%")
    print(f"P(Good)    : {outcome['probability_good'] * 100:.2f}%")
    print(f"P(Bad)     : {outcome['probability_bad'] * 100:.2f}%")
