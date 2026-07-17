# 🩺 Clinical Disease Diagnostics Engine

An end-to-end, production-quality machine learning project that predicts **Diabetes Risk**
from routine clinical measurements. It trains and compares three supervised learning
models, automatically selects the best performer, and serves predictions through an
interactive Streamlit dashboard designed to look and feel like a hospital-grade
clinical tool.

> ⚠️ **Disclaimer:** This project is for educational and research purposes only. It is
> **not** a certified medical device and must never be used as a substitute for
> professional medical advice, diagnosis, or treatment.

---

## 📌 Project Overview

| | |
|---|---|
| **Task** | Binary classification — diabetes risk prediction |
| **Dataset** | Pima Indians Diabetes Dataset (768 patients, 8 features) |
| **Models compared** | Support Vector Machine, Random Forest, XGBoost |
| **Selection criterion** | Best F1 Score (tie-break: ROC-AUC) |
| **Interface** | Streamlit web dashboard |

### Latest training results

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| **XGBoost 🏆** | 0.7931 | 0.6739 | 0.7750 | **0.7209** | 0.8339 |
| Random Forest | 0.7759 | 0.6458 | 0.7750 | 0.7045 | 0.8329 |
| SVM | 0.7328 | 0.5918 | 0.7250 | 0.6517 | 0.8178 |

*(Regenerated automatically every time `python main.py` is run — the exact numbers may
shift slightly between runs depending on the SMOTE random state and data split.)*

---

## 📁 Folder Structure

```
Clinical-Disease-Diagnostics-Engine/
│
├── data/
│   └── diabetes.csv                # Raw dataset
│
├── models/                         # Generated after training
│   ├── best_model.pkl              # Auto-selected best model
│   ├── scaler.pkl                  # Fitted StandardScaler
│   ├── encoders.pkl                # Fitted LabelEncoders (empty for this dataset)
│   └── feature_names.pkl           # Ordered feature list used at inference time
│
├── outputs/                        # Generated after training
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── model_comparison.csv
│   ├── feature_importance.png
│   ├── class_distribution.png
│   ├── correlation_heatmap.png
│   ├── histograms.png
│   ├── boxplots.png
│   └── pairplot.png
│
├── src/
│   ├── __init__.py
│   ├── utils.py                    # Logging, paths, risk-category helper
│   ├── preprocessing.py            # Cleaning, encoding, scaling, split, SMOTE
│   ├── eda.py                      # Exploratory data analysis plots
│   ├── train_models.py             # Trains & compares SVM / RF / XGBoost
│   ├── evaluation.py               # Metrics, confusion matrix, ROC curve
│   ├── feature_importance.py       # Native / permutation importance
│   └── predict.py                  # Loads artifacts & scores new patients
│
├── streamlit_app.py                # Interactive dashboard
├── main.py                         # Orchestrates the full training pipeline
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Installation

```bash
# 1. Clone or unzip the project, then move into it
cd Clinical-Disease-Diagnostics-Engine

# 2. (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

## 📦 Requirements

- Python 3.9+
- pandas, numpy, scikit-learn
- xgboost, imbalanced-learn
- matplotlib, seaborn, plotly
- streamlit, joblib

All pinned in [`requirements.txt`](./requirements.txt).

---

## 🚀 How to Train the Models

```bash
python main.py
```

This single command runs the entire pipeline:

1. **Preprocessing** — detects column types, treats physiologically-impossible
   zeros (e.g. `Glucose == 0`) as missing, imputes with the median, removes
   duplicates, encodes any categorical columns, scales features, and performs
   a stratified 70/15/15 train/validation/test split. SMOTE is applied to the
   training split only if the classes are imbalanced.
2. **EDA** — saves class distribution, correlation heatmap, histograms,
   boxplots, and a pair plot to `outputs/`.
3. **Training** — fits SVM, Random Forest, and XGBoost with reasonable
   hyperparameters.
4. **Evaluation** — computes Accuracy, Precision, Recall, F1, and ROC-AUC on
   the held-out test set; saves a confusion matrix and ROC curve comparison.
5. **Model selection** — automatically picks the best model by F1 Score
   (tie-break ROC-AUC) and persists it to `models/best_model.pkl`.
6. **Feature importance** — native importances for tree models, permutation
   importance as a fallback (e.g. for SVM).

## 🖥️ How to Launch the Dashboard

```bash
streamlit run streamlit_app.py
```

Then open the URL Streamlit prints (typically `http://localhost:8501`).

### Dashboard pages

- **Patient Information** — sliders/number inputs auto-generated from the
  dataset's column ranges.
- **Prediction** — click **Predict Disease Risk** to see the prediction,
  probability gauge, pie chart, bar chart, and a color-coded risk badge:
  - 0–30% → 🟢 Low Risk
  - 31–70% → 🟠 Moderate Risk
  - 71–100% → 🔴 High Risk
- **Model Performance** — comparison table, confusion matrix, ROC curve,
  feature importance, and full EDA gallery.
- **About** — project description, algorithms, dataset info, and workflow.

## 🔮 Using the Prediction Module Directly

```python
from src.predict import predict_single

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

result = predict_single(sample_patient)
print(result)
# {'probability': 0.61, 'probability_pct': 61.22, 'prediction': 1,
#  'prediction_label': 'Diabetes Likely', 'risk_category': 'Moderate Risk', ...}
```

---

## 📸 Screenshots

_Add screenshots of the running dashboard here:_

- `docs/screenshot_patient_info.png`
- `docs/screenshot_prediction.png`
- `docs/screenshot_model_performance.png`

---

## 🔭 Future Improvements

- Hyperparameter tuning via `GridSearchCV` / `Optuna` for all three models.
- Add SHAP-based explainability for individual predictions.
- Support multi-disease diagnostics (extend beyond diabetes).
- Add authentication and patient-record persistence for real clinical use.
- Containerize with Docker and add CI/CD for automated retraining.
- Add unit tests (`pytest`) for the preprocessing and prediction pipelines.

---

## 👨‍💻 Developer Notes

Built with production-quality practices: type hints, docstrings, structured
logging, modular `src/` layout, and clear separation between preprocessing,
training, evaluation, and serving code.
