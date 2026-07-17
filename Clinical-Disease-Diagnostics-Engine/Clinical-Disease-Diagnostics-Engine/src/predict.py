"""
predict.py
----------
Prediction module for the Clinical Disease Diagnostics Engine.

Loads the persisted best model, scaler, and encoders, and exposes a simple
function to score new patient data, returning:
    * Disease probability
    * Binary prediction
    * Risk category (Low / Moderate / High)
"""

from __future__ import annotations

import os
from typing import Dict, List, Union

import joblib
import numpy as np
import pandas as pd

from src.utils import (
    BEST_MODEL_PATH,
    ENCODERS_PATH,
    MODELS_DIR,
    SCALER_PATH,
    get_logger,
    risk_category,
)

logger = get_logger(__name__)


class DiabetesRiskPredictor:
    """Loads all model artifacts once and serves predictions for new patients."""

    def __init__(
        self,
        model_path: str = BEST_MODEL_PATH,
        scaler_path: str = SCALER_PATH,
        encoders_path: str = ENCODERS_PATH,
    ) -> None:
        """Load the model, scaler, encoders, and feature name order from disk.

        Args:
            model_path: Path to the pickled best model.
            scaler_path: Path to the pickled fitted scaler.
            encoders_path: Path to the pickled dict of label encoders.

        Raises:
            FileNotFoundError: If any required artifact is missing.
        """
        for path in (model_path, scaler_path, encoders_path):
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Required model artifact not found: {path}. "
                    "Please run `python main.py` to train the models first."
                )

        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.encoders = joblib.load(encoders_path)

        feature_names_path = os.path.join(MODELS_DIR, "feature_names.pkl")
        self.feature_names: List[str] = joblib.load(feature_names_path)

        logger.info("DiabetesRiskPredictor initialized with features: %s", self.feature_names)

    def _prepare_input(self, patient_data: Dict[str, Union[float, int, str]]) -> np.ndarray:
        """Convert a raw patient-data dict into a scaled, ordered feature array.

        Args:
            patient_data: Mapping of feature name -> raw value.

        Returns:
            A 2D numpy array of shape (1, n_features), scaled and ready for
            model inference.
        """
        row = {}
        for feature in self.feature_names:
            if feature not in patient_data:
                raise ValueError(f"Missing required feature: '{feature}'")
            value = patient_data[feature]

            if feature in self.encoders:
                encoder = self.encoders[feature]
                value = encoder.transform([str(value)])[0]

            row[feature] = value

        df_row = pd.DataFrame([row], columns=self.feature_names)
        scaled = self.scaler.transform(df_row)
        return scaled

    def predict(self, patient_data: Dict[str, Union[float, int, str]]) -> Dict[str, object]:
        """Predict diabetes risk for a single new patient.

        Args:
            patient_data: Mapping of feature name -> raw value, matching the
                columns the model was trained on (excluding the target).

        Returns:
            Dictionary with keys: ``probability`` (float 0-1), ``prediction``
            (0 or 1), ``risk_category`` (str), and ``risk_color`` (hex str).
        """
        X = self._prepare_input(patient_data)

        probability = float(self.model.predict_proba(X)[0, 1])
        prediction = int(probability >= 0.5)
        label, color = risk_category(probability)

        result = {
            "probability": probability,
            "probability_pct": round(probability * 100, 2),
            "prediction": prediction,
            "prediction_label": "Diabetes Likely" if prediction == 1 else "Diabetes Unlikely",
            "risk_category": label,
            "risk_color": color,
        }

        logger.info("Prediction result: %s", result)
        return result


def predict_single(patient_data: Dict[str, Union[float, int, str]]) -> Dict[str, object]:
    """Convenience function: load the predictor and score one patient.

    Args:
        patient_data: Mapping of feature name -> raw value.

    Returns:
        Prediction result dictionary (see ``DiabetesRiskPredictor.predict``).
    """
    predictor = DiabetesRiskPredictor()
    return predictor.predict(patient_data)


if __name__ == "__main__":
    # Example usage with a sample patient record.
    sample_patient = {
        "Pregnancies": 2,
        "Glucose": 130,
        "BloodPressure": 70,
        "SkinThickness": 25,
        "Insulin": 80,
        "BMI": 28.5,
        "DiabetesPedigreeFunction": 0.5,
        "Age": 35,
    }
    output = predict_single(sample_patient)
    print(output)
