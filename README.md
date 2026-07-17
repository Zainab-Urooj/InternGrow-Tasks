# Predictive Credit Risk Engine

A production-quality machine learning system that predicts whether a bank customer represents a **Good Credit Risk** or a **Bad Credit Risk**, built on the original **UCI Statlog German Credit Data** dataset.

---

## 1. Project Overview

Credit risk assessment is a core function of retail banking: before extending a loan, a bank must estimate the likelihood that the applicant will repay it. This project builds an end-to-end, reproducible ML pipeline that:

- Performs complete Exploratory Data Analysis (EDA) on the German Credit dataset.
- Cleans and preprocesses the data (encoding, scaling, imbalance correction).
- Trains and compares two classification models — **Logistic Regression** and **Decision Tree**.
- Automatically selects the best model based on F1-Score and ROC-AUC.
- Saves the winning model and exposes a ready-to-use prediction function for new customers.

The entire ML pipeline runs from a single command: `python main.py`. A Flask
web frontend (`python app.py`, see Section 6) is also included so the saved
model can be used from a browser instead of the command line.

---

## 2. Dataset Information

**Source:** [UCI Machine Learning Repository — Statlog (German Credit Data)](https://archive.ics.uci.edu/ml/datasets/Statlog+(German+Credit+Data)), donated by Prof. Dr. Hans Hofmann (University of Hamburg), 1994.

- **Instances:** 1,000 customers
- **Features:** 20 attributes (7 numerical, 13 categorical), coded using the original Statlog attribute codes (e.g. `A11`, `A34`, `A93`)
- **Target column:** `class`
  - `1` = **Good Credit Risk**
  - `2` = **Bad Credit Risk**
  - The pipeline remaps this internally to `1 = Good`, `0 = Bad` for modeling.
- **Class distribution:** 700 Good / 300 Bad — a real, moderately imbalanced distribution (not synthetic), which is why SMOTE is applied during training.

| # | Column | Type | Description |
|---|--------|------|-------------|
| 1 | `checking_account_status` | categorical | Status of existing checking account |
| 2 | `duration_months` | numerical | Loan duration in months |
| 3 | `credit_history` | categorical | Credit history |
| 4 | `purpose` | categorical | Purpose of the loan |
| 5 | `credit_amount` | numerical | Credit amount requested |
| 6 | `savings_account` | categorical | Savings account / bonds |
| 7 | `employment_since` | categorical | Present employment duration |
| 8 | `installment_rate` | numerical | Installment rate (% of disposable income) |
| 9 | `personal_status_sex` | categorical | Personal status and sex |
| 10 | `other_debtors` | categorical | Other debtors / guarantors |
| 11 | `residence_since` | numerical | Years at present residence |
| 12 | `property` | categorical | Property ownership |
| 13 | `age` | numerical | Age in years |
| 14 | `other_installment_plans` | categorical | Other installment plans |
| 15 | `housing` | categorical | Housing situation |
| 16 | `existing_credits_count` | numerical | Number of existing credits at this bank |
| 17 | `job` | categorical | Job classification |
| 18 | `num_dependents` | numerical | Number of dependents |
| 19 | `telephone` | categorical | Telephone registered |
| 20 | `foreign_worker` | categorical | Foreign worker status |
| 21 | `class` | target | 1 = Good, 2 = Bad |

The full attribute-code dictionary (what `A11`, `A34`, etc. mean) is documented in the [official Statlog dataset description](https://archive.ics.uci.edu/ml/datasets/Statlog+(German+Credit+Data)).

---

## 3. Folder Structure

```
Predictive-Credit-Risk-Engine/
│
├── data/
│   └── german_credit.csv          # Raw dataset (20 features + class target)
│
├── src/
│   ├── preprocessing.py           # EDA, cleaning, encoding, scaling, splitting, SMOTE
│   ├── train_models.py            # Logistic Regression + Decision Tree training
│   ├── evaluation.py              # Metrics, confusion matrices, ROC curves, comparison table
│   ├── feature_importance.py      # Decision Tree & permutation importance plots
│   ├── predict.py                 # Load saved model and predict new customers
│   └── utils.py                   # Shared paths, logging, and helper utilities
│
├── models/
│   └── best_model.pkl             # Saved best model bundle (model + scaler + schema)
│
├── outputs/
│   ├── class_distribution.png
│   ├── correlation_heatmap.png
│   ├── histograms.png
│   ├── boxplots.png
│   ├── confusion_matrix_logistic_regression.png
│   ├── confusion_matrix_decision_tree.png
│   ├── roc_curve.png
│   ├── feature_importance.png
│   └── permutation_importance.png
│
├── templates/
│   └── index.html                 # Web frontend: application form + result panel
│
├── static/
│   ├── style.css                  # Frontend styling (responsive, modern UI)
│   └── script.js                  # Frontend behavior (fetch, validation, live updates)
│
├── app.py                         # Flask web server (serves the UI + /predict API)
├── main.py                        # Single entry point: runs the entire ML pipeline
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 4. Installation

**Prerequisites:** Python 3.9+ and VS Code (recommended, with the Python extension installed).

1. Clone or download this project folder, then open it in VS Code.
2. (Recommended) Create and activate a virtual environment:

   ```bash
   python -m venv venv

   # Windows
   venv\Scripts\activate

   # macOS / Linux
   source venv/bin/activate
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

> **Note on VS Code / Pylance:** `main.py` and `app.py` both add `src/` to
> `sys.path` at runtime, so `python main.py` and `python app.py` run correctly
> as-is. However, Pylance (the editor's static analyzer) can't see that
> runtime path change, so it may show "Import could not be resolved" warnings
> for modules like `preprocessing` or `predict` — these are editor-only
> warnings, not real errors. A `.vscode/settings.json` is included in this
> project that points Pylance at `./src`, so the warnings should disappear
> automatically once you open the folder in VS Code. If they persist, run
> **"Python: Restart Language Server"** from the Command Palette (Ctrl+Shift+P
> / Cmd+Shift+P).

---

## 5. How to Run

From the project root directory, simply run:

```bash
python main.py
```

This single command will:

1. Load `data/german_credit.csv` and run full EDA (console output + plots saved to `outputs/`).
2. Clean the data and encode/scale features.
3. Split into 70% train / 15% validation / 15% test (stratified).
4. Apply SMOTE to the training set only.
5. Train Logistic Regression and Decision Tree models.
6. Evaluate both on the test set, print a comparison table, and save all evaluation plots.
7. Plot Decision Tree and permutation feature importance.
8. Save the best-performing model to `models/best_model.pkl`.
9. Run one worked example prediction to confirm the saved model works end-to-end.

To predict a new customer programmatically after training, use `src/predict.py`:

```python
from src.predict import predict_credit_risk

customer = {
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

result = predict_credit_risk(customer)
print(result)
# {'prediction': 'Good Credit Risk', 'confidence': 0.99, 'probability_good': 0.99, 'probability_bad': 0.01}
```

You can also run it directly for a demo prediction:

```bash
python src/predict.py
```

---

## 6. Web Application (Flask Frontend)

On top of the command-line pipeline, this project includes a browser-based
interface for scoring individual applicants without writing any code.

**How it works:** `app.py` is a thin Flask server. It loads the already-trained
model bundle from `models/best_model.pkl` once at startup, serves
`templates/index.html` as the UI, and exposes a `/predict` endpoint that the
page calls with `fetch()`. It does **not** retrain or re-evaluate anything —
all scoring reuses the exact same encoding/scaling/prediction logic already
defined in `src/predict.py`.

### Prerequisites

You must train a model first (the web app has nothing to serve otherwise):

```bash
python main.py
```

This creates `models/best_model.pkl`, which `app.py` loads on startup.

### Running the web app

From the project root:

```bash
python app.py
```

Then open your browser to:

```
http://127.0.0.1:5000
```

You'll see a two-panel interface:

- **Left — New Credit Application:** a form covering every one of the 20
  attributes the model was trained on, grouped into five sections
  (Applicant Identity, Housing & Property, Employment, Banking Relationship,
  Loan Request). Categorical attributes are dropdowns; numerical attributes
  are number inputs with sensible min/max bounds.
- **Right — Verdict panel:** after you click **Assess Credit Risk**, this
  panel fills in with the prediction (**Good Credit Risk** in green or
  **Bad Credit Risk** in red), a confidence gauge, and the underlying
  probabilities for both classes — all without a page reload.

The **Reset Form** button clears the form and returns the result panel to its
empty state. The small status pill in the top-right of the header shows
whether a trained model was found (`Model ready`) or not.

### API reference

| Route | Method | Description |
|---|---|---|
| `/` | GET | Serves the single-page frontend. |
| `/predict` | POST | Accepts a JSON body with all 20 raw feature fields (same names/coded values as `src/predict.py`) and returns `{"prediction", "confidence", "probability_good", "probability_bad", "model_used"}`. |
| `/health` | GET | Returns `{"status": "ok", "model_available": true/false}` — used by the frontend to show model readiness. |

Example request:

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
        "checking_account_status": "A11", "duration_months": 24,
        "credit_history": "A32", "purpose": "A43", "credit_amount": 3500,
        "savings_account": "A61", "employment_since": "A73",
        "installment_rate": 3, "personal_status_sex": "A93",
        "other_debtors": "A101", "residence_since": 2, "property": "A121",
        "age": 35, "other_installment_plans": "A143", "housing": "A152",
        "existing_credits_count": 1, "job": "A173", "num_dependents": 1,
        "telephone": "A192", "foreign_worker": "A201"
      }'
```

---

## 7. Technologies Used

| Category | Tools |
|---|---|
| Language | Python 3 |
| Data handling | pandas, numpy |
| Visualization | matplotlib, seaborn |
| Machine Learning | scikit-learn (Logistic Regression, Decision Tree, metrics, preprocessing) |
| Imbalanced data handling | imbalanced-learn (SMOTE) |
| Model persistence | joblib |
| Environment | VS Code (standard `.py` scripts, no notebooks) |

---

## 8. Model Comparison & Results

Both models are evaluated on the same held-out **test set (15%, untouched by SMOTE)**. Example results from a full pipeline run:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | ~0.68 | ~0.78 | ~0.76 | ~0.77 | ~0.72 |
| Decision Tree | ~0.69 | ~0.81 | ~0.72 | ~0.76 | ~0.72 |

> Exact numbers will vary slightly between the two models depending on the random seed and are printed to the console (and saved in the plots) every time `main.py` is run. The pipeline automatically selects the winner by **F1-Score** (tie-broken by **ROC-AUC**) and saves it to `models/best_model.pkl`.

All supporting visualizations — confusion matrices, ROC curves, and feature importance plots — are saved automatically to the `outputs/` folder on every run.

**Key insight from feature importance:** `checking_account_status`, `credit_amount`, `duration_months`, and `credit_history` consistently rank among the most predictive features for both the Decision Tree's built-in importance and model-agnostic permutation importance — consistent with domain intuition (a customer's existing account standing and loan terms are strong risk signals).

---

## 9. Future Improvements

- **Model expansion:** Add ensemble methods (Random Forest, Gradient Boosting/XGBoost) and compare against the current baselines.
- **Hyperparameter tuning:** Use `GridSearchCV` / `RandomizedSearchCV` / Optuna to tune the Decision Tree depth, Logistic Regression regularization strength, etc.
- **Cost-sensitive evaluation:** The original Statlog dataset ships with a cost matrix (misclassifying a bad customer as good costs 5x more than the reverse); incorporating this into model selection would better reflect real business impact.
- **Explainability:** Add SHAP value analysis for per-prediction explanations, useful for regulatory transparency in credit decisioning.
- **API deployment:** Wrap `predict.py` in a FastAPI/Flask service for real-time scoring.
- **Monitoring:** Add data/model drift detection for production use, since credit behavior patterns shift over time.
- **Cross-validation:** Replace the single train/val/test split with k-fold cross-validation for more robust performance estimates given the modest dataset size (1,000 rows).

---

## Notes on Data Integrity

This project intentionally uses the **original UCI Statlog German Credit dataset** (with its real, documented `class` target), not a modified Kaggle re-upload that omits the target column. This ensures every metric reported above reflects a genuine classification task rather than a fabricated label.
