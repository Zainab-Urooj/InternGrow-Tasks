"""
app.py
------
Flask web application that puts a browser-based front end on top of the
already-trained Predictive Credit Risk Engine model.

IMPORTANT: This file does NOT retrain, re-evaluate, or otherwise modify
the machine learning pipeline. It only:
    1. Loads the already-saved model bundle from models/best_model.pkl
       (trained by running `python main.py`).
    2. Serves the single-page frontend (templates/index.html).
    3. Accepts new-customer data from that frontend, reuses the existing,
       unmodified `src/predict.py` logic to score it, and returns the
       result as JSON.

All prediction logic (encoding, scaling, probability calculation, label
thresholding) lives in src/predict.py exactly as it did before this file
was added; app.py only calls into it.

Run with:
    python app.py

Then open http://127.0.0.1:5000 in a browser.
"""

import os
import sys

from flask import Flask, jsonify, render_template, request

# Make the existing src/ package importable, exactly as main.py does.
SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
sys.path.append(SRC_DIR)

# Reuse the project's existing, unmodified modules.
from predict import _prepare_customer_row, load_model_bundle  # noqa: E402
from preprocessing import NUMERICAL_COLUMNS  # noqa: E402
from utils import MODEL_PATH, get_logger  # noqa: E402

logger = get_logger("app")

app = Flask(__name__)

# The 20 raw feature fields the model was trained on (same names used
# throughout preprocessing.py / predict.py). Kept here only so the API
# can validate incoming JSON payloads before scoring them.
REQUIRED_FIELDS = [
    "checking_account_status", "duration_months", "credit_history", "purpose",
    "credit_amount", "savings_account", "employment_since", "installment_rate",
    "personal_status_sex", "other_debtors", "residence_since", "property",
    "age", "other_installment_plans", "housing", "existing_credits_count",
    "job", "num_dependents", "telephone", "foreign_worker",
]

# The model bundle (model + scaler + feature schema) is loaded once at
# startup and cached in memory, rather than being re-read from disk on
# every request. This is a pure serving-layer optimization: the actual
# loading function (load_model_bundle) and everything it returns come
# straight from the existing, unmodified src/predict.py.
_MODEL_BUNDLE = None


def get_model_bundle():
    """Return the cached model bundle, loading it from disk on first use."""
    global _MODEL_BUNDLE
    if _MODEL_BUNDLE is None:
        _MODEL_BUNDLE = load_model_bundle()
        logger.info("Model bundle loaded: %s", _MODEL_BUNDLE.get("model_name", "unknown model"))
    return _MODEL_BUNDLE


def _validate_payload(payload):
    """Check that a JSON payload contains every required field with a usable value.

    Returns a list of human-readable error messages (empty if the
    payload is valid).
    """
    errors = []

    if not isinstance(payload, dict):
        return ["Request body must be a JSON object."]

    for field in REQUIRED_FIELDS:
        if field not in payload or payload[field] in (None, ""):
            errors.append(f"Missing value for '{field}'.")
            continue

        if field in NUMERICAL_COLUMNS:
            try:
                float(payload[field])
            except (TypeError, ValueError):
                errors.append(f"Field '{field}' must be a number.")

    return errors


@app.route("/")
def index():
    """Serve the single-page frontend."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Score a single customer record and return the risk prediction as JSON.

    Expected JSON body: one key per entry in REQUIRED_FIELDS, using the
    same coded categorical values (e.g. "A11", "A93") and raw numeric
    values the model was trained on.
    """
    payload = request.get_json(silent=True)

    errors = _validate_payload(payload)
    if errors:
        return jsonify({"error": "Invalid input.", "details": errors}), 400

    try:
        bundle = get_model_bundle()
    except FileNotFoundError as exc:
        logger.error("Model unavailable: %s", exc)
        return jsonify({
            "error": "No trained model is available yet. Run 'python main.py' first "
                     "to train and save a model, then restart this server."
        }), 503

    try:
        customer = {}
        for field in REQUIRED_FIELDS:
            value = payload[field]
            customer[field] = float(value) if field in NUMERICAL_COLUMNS else str(value)

        model = bundle["model"]
        scaler = bundle["scaler"]
        feature_columns = bundle["feature_columns"]

        # Reuses the exact, unmodified row-preparation logic from
        # src/predict.py (one-hot alignment + scaling of numeric fields).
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
            "model_used": bundle.get("model_name", "unknown"),
        }
        logger.info("Prediction served: %s", result)
        return jsonify(result), 200

    except ValueError as exc:
        logger.warning("Prediction request rejected: %s", exc)
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001
        logger.error("Unexpected error while scoring request: %s", exc)
        return jsonify({"error": "An unexpected error occurred while generating the prediction."}), 500


@app.route("/health")
def health():
    """Simple readiness check used by the frontend and useful for debugging."""
    return jsonify({"status": "ok", "model_available": os.path.exists(MODEL_PATH)})


if __name__ == "__main__":
    if not os.path.exists(MODEL_PATH):
        logger.warning(
            "No trained model found at %s. The web app will start, but predictions "
            "will fail until you run 'python main.py' to train and save a model.",
            MODEL_PATH,
        )
    else:
        # Warm the cache so the very first request isn't slowed down by a disk read.
        get_model_bundle()

    app.run(debug=True, host="0.0.0.0", port=5000)
