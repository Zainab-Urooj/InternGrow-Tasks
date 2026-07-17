"""
streamlit_app.py
-----------------
Clinical Disease Diagnostics Engine — Streamlit Dashboard.

A modern, professional hospital-themed dashboard (blue + white) with:
    * Sidebar navigation: Patient Information, Prediction, Model Performance, About
    * Dynamically generated patient-input widgets based on the dataset schema
    * Prediction results with metric cards, colored risk badges, and charts
    * Model performance comparison (confusion matrix, ROC curve, comparison table)

Run with:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import os
from typing import Dict

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.predict import DiabetesRiskPredictor
from src.utils import (
    BEST_MODEL_PATH,
    DATA_PATH,
    MODELS_DIR,
    OUTPUTS_DIR,
    SCALER_PATH,
)

# --------------------------------------------------------------------------- #
# Page configuration
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Clinical Disease Diagnostics Engine",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Global styling — Blue + White hospital theme
# --------------------------------------------------------------------------- #
PRIMARY_BLUE = "#0B5FA5"
DEEP_BLUE = "#073B69"
LIGHT_BLUE = "#EAF3FB"
ACCENT_TEAL = "#12A594"
DANGER_RED = "#E23744"
WARNING_AMBER = "#F2994A"
SUCCESS_GREEN = "#1DB954"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
    }}

    .main {{
        background-color: #FFFFFF;
    }}

    h1, h2, h3 {{
        font-family: 'Poppins', sans-serif;
        color: {DEEP_BLUE};
    }}

    section[data-testid="stSidebar"] {{
        background-color: {DEEP_BLUE};
    }}
    section[data-testid="stSidebar"] * {{
        color: #FFFFFF !important;
    }}
    section[data-testid="stSidebar"] .stRadio > label {{
        font-weight: 600;
    }}

    .app-header {{
        background: linear-gradient(135deg, {PRIMARY_BLUE} 0%, {DEEP_BLUE} 100%);
        padding: 28px 36px;
        border-radius: 14px;
        color: white;
        margin-bottom: 28px;
        box-shadow: 0 6px 18px rgba(7, 59, 105, 0.18);
    }}
    .app-header h1 {{
        color: white !important;
        margin-bottom: 4px;
        font-size: 2rem;
    }}
    .app-header p {{
        color: #DCEAFB;
        margin: 0;
        font-size: 1rem;
    }}

    .metric-card {{
        background: {LIGHT_BLUE};
        border-radius: 12px;
        padding: 20px 22px;
        border-left: 6px solid {PRIMARY_BLUE};
        box-shadow: 0 2px 8px rgba(11, 95, 165, 0.08);
    }}
    .metric-card h3 {{
        margin: 0 0 6px 0;
        font-size: 0.85rem;
        color: {PRIMARY_BLUE};
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }}
    .metric-card p {{
        margin: 0;
        font-size: 1.7rem;
        font-weight: 700;
        color: {DEEP_BLUE};
    }}

    .risk-badge {{
        display: inline-block;
        padding: 10px 24px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 1.1rem;
        color: white;
    }}

    .section-divider {{
        border-top: 1px solid #E1E8F0;
        margin: 28px 0;
    }}

    div[data-testid="stMetricValue"] {{
        color: {DEEP_BLUE};
    }}

    .stButton > button {{
        background-color: {PRIMARY_BLUE};
        color: white;
        border-radius: 8px;
        padding: 10px 28px;
        font-weight: 600;
        border: none;
    }}
    .stButton > button:hover {{
        background-color: {DEEP_BLUE};
        color: white;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Cached loaders
# --------------------------------------------------------------------------- #
@st.cache_data
def load_dataset() -> pd.DataFrame:
    """Load the raw diabetes dataset for schema inspection and charts."""
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_predictor() -> DiabetesRiskPredictor:
    """Load the trained predictor (model + scaler + encoders)."""
    return DiabetesRiskPredictor()


@st.cache_data
def load_comparison_table() -> pd.DataFrame:
    """Load the model comparison CSV generated during training."""
    path = os.path.join(OUTPUTS_DIR, "model_comparison.csv")
    return pd.read_csv(path, index_col=0)


def artifacts_available() -> bool:
    """Check whether the model has been trained already."""
    return os.path.exists(BEST_MODEL_PATH) and os.path.exists(SCALER_PATH)


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
def render_header() -> None:
    st.markdown(
        """
        <div class="app-header">
            <h1>🩺 Clinical Disease Diagnostics Engine</h1>
            <p>AI-powered diabetes risk assessment for clinical decision support</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Widget schema — dynamically derived from dataset column ranges
# --------------------------------------------------------------------------- #
FEATURE_LABELS: Dict[str, str] = {
    "Pregnancies": "Number of Pregnancies",
    "Glucose": "Plasma Glucose Concentration (mg/dL)",
    "BloodPressure": "Diastolic Blood Pressure (mm Hg)",
    "SkinThickness": "Triceps Skinfold Thickness (mm)",
    "Insulin": "2-Hour Serum Insulin (mu U/mL)",
    "BMI": "Body Mass Index (kg/m²)",
    "DiabetesPedigreeFunction": "Diabetes Pedigree Function",
    "Age": "Age (years)",
}

FEATURE_HELP: Dict[str, str] = {
    "Pregnancies": "Total number of times the patient has been pregnant.",
    "Glucose": "Plasma glucose concentration from an oral glucose tolerance test.",
    "BloodPressure": "Diastolic blood pressure measurement.",
    "SkinThickness": "Skinfold thickness measured at the triceps.",
    "Insulin": "Serum insulin level measured two hours post-glucose load.",
    "BMI": "Body Mass Index, calculated as weight in kg / (height in m)^2.",
    "DiabetesPedigreeFunction": "A function that scores likelihood of diabetes based on family history.",
    "Age": "Patient's age in years.",
}


def build_patient_form(df: pd.DataFrame) -> Dict[str, float]:
    """Render sliders/number inputs for every feature column, auto-derived
    from the dataset's min/max/median, and return the collected values.

    Args:
        df: Raw dataset (used to infer widget ranges).

    Returns:
        Dictionary of feature name -> value entered by the user.
    """
    feature_cols = [c for c in df.columns if c != "Outcome"]
    patient_data: Dict[str, float] = {}

    col_a, col_b = st.columns(2)
    columns_cycle = [col_a, col_b]

    for i, col in enumerate(feature_cols):
        target_col = columns_cycle[i % 2]
        col_min = float(df[col].min())
        col_max = float(df[col].max())
        col_median = float(df[col].median())
        is_integer_like = pd.api.types.is_integer_dtype(df[col])

        label = FEATURE_LABELS.get(col, col)
        help_text = FEATURE_HELP.get(col, "")

        with target_col:
            if is_integer_like:
                patient_data[col] = st.slider(
                    label,
                    min_value=int(col_min),
                    max_value=int(col_max),
                    value=int(col_median),
                    step=1,
                    help=help_text,
                    key=f"input_{col}",
                )
            else:
                patient_data[col] = st.slider(
                    label,
                    min_value=round(col_min, 2),
                    max_value=round(col_max, 2),
                    value=round(col_median, 2),
                    step=0.01,
                    help=help_text,
                    key=f"input_{col}",
                )

    return patient_data


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_patient_information(df: pd.DataFrame) -> None:
    st.subheader("📋 Patient Information")
    st.write(
        "Enter the patient's clinical measurements below. These values will be used "
        "on the **Prediction** page to assess diabetes risk. Widgets and ranges are "
        "generated automatically from the training dataset."
    )

    patient_data = build_patient_form(df)
    st.session_state["patient_data"] = patient_data

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    st.write("**Current input summary**")
    st.dataframe(
        pd.DataFrame([patient_data]).T.rename(columns={0: "Value"}),
        use_container_width=True,
    )
    st.info("Go to the **Prediction** page from the sidebar to generate a diabetes risk assessment.")


def page_prediction() -> None:
    st.subheader("🔬 Diabetes Risk Prediction")

    if not artifacts_available():
        st.warning(
            "No trained model found. Please run `python main.py` first to train "
            "and save the model artifacts."
        )
        return

    if "patient_data" not in st.session_state:
        st.info("No patient data entered yet. Please visit **Patient Information** first, or use the defaults below.")
        df = load_dataset()
        st.session_state["patient_data"] = {
            c: float(df[c].median()) for c in df.columns if c != "Outcome"
        }

    patient_data = st.session_state["patient_data"]

    st.write("**Patient values to be scored:**")
    st.dataframe(
        pd.DataFrame([patient_data]).T.rename(columns={0: "Value"}),
        use_container_width=True,
    )

    predict_clicked = st.button("🔎 Predict Disease Risk", use_container_width=False)

    if predict_clicked:
        predictor = load_predictor()
        result = predictor.predict(patient_data)
        st.session_state["last_result"] = result

    if "last_result" in st.session_state:
        result = st.session_state["last_result"]
        render_prediction_result(result)


def render_prediction_result(result: Dict[str, object]) -> None:
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    color_map = {
        "Low Risk": SUCCESS_GREEN,
        "Moderate Risk": WARNING_AMBER,
        "High Risk": DANGER_RED,
    }
    badge_color = color_map.get(result["risk_category"], PRIMARY_BLUE)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f"""<div class="metric-card"><h3>Prediction</h3>
            <p>{result['prediction_label']}</p></div>""",
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""<div class="metric-card"><h3>Disease Probability</h3>
            <p>{result['probability_pct']}%</p></div>""",
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""<div class="metric-card"><h3>Risk Level</h3>
            <span class="risk-badge" style="background-color:{badge_color};">
            {result['risk_category']}</span></div>""",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=result["probability_pct"],
                title={"text": "Disease Probability (%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": PRIMARY_BLUE},
                    "steps": [
                        {"range": [0, 30], "color": "#D5F5E3"},
                        {"range": [30, 70], "color": "#FDEBD0"},
                        {"range": [70, 100], "color": "#FADBD8"},
                    ],
                    "threshold": {
                        "line": {"color": DANGER_RED, "width": 4},
                        "thickness": 0.75,
                        "value": result["probability_pct"],
                    },
                },
            )
        )
        fig_gauge.update_layout(height=320, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_gauge, use_container_width=True)

    with chart_col2:
        fig_pie = go.Figure(
            data=[
                go.Pie(
                    labels=["Disease Probability", "No Disease Probability"],
                    values=[result["probability_pct"], 100 - result["probability_pct"]],
                    hole=0.55,
                    marker=dict(colors=[PRIMARY_BLUE, LIGHT_BLUE]),
                )
            ]
        )
        fig_pie.update_layout(
            title="Probability Breakdown", height=320, margin=dict(l=20, r=20, t=50, b=20)
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    fig_bar = go.Figure(
        data=[
            go.Bar(
                x=["No Diabetes", "Diabetes"],
                y=[100 - result["probability_pct"], result["probability_pct"]],
                marker_color=[ACCENT_TEAL, DANGER_RED],
                text=[f"{100 - result['probability_pct']:.1f}%", f"{result['probability_pct']:.1f}%"],
                textposition="auto",
            )
        ]
    )
    fig_bar.update_layout(
        title="Class Probability Bar Chart", yaxis_title="Probability (%)", height=350
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    if result["risk_category"] == "High Risk":
        st.error(
            "⚠️ High risk detected. Clinical follow-up and further diagnostic testing "
            "(e.g. HbA1c, fasting glucose) is strongly recommended."
        )
    elif result["risk_category"] == "Moderate Risk":
        st.warning(
            "This patient shows moderate risk indicators. Consider lifestyle counseling "
            "and periodic monitoring."
        )
    else:
        st.success("Low risk indicators. Routine screening is recommended per standard guidelines.")


def page_model_performance() -> None:
    st.subheader("📊 Model Performance")

    if not os.path.exists(os.path.join(OUTPUTS_DIR, "model_comparison.csv")):
        st.warning("No evaluation artifacts found. Please run `python main.py` first.")
        return

    comparison_df = load_comparison_table()
    best_model_name = comparison_df.index[0]

    st.write(f"**Best performing model:** 🏆 `{best_model_name}`")
    st.dataframe(comparison_df.style.format("{:.4f}").background_gradient(cmap="Blues"), use_container_width=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        cm_path = os.path.join(OUTPUTS_DIR, "confusion_matrix.png")
        if os.path.exists(cm_path):
            st.image(cm_path, caption="Confusion Matrix", use_container_width=True)
    with col2:
        roc_path = os.path.join(OUTPUTS_DIR, "roc_curve.png")
        if os.path.exists(roc_path):
            st.image(roc_path, caption="ROC Curve Comparison", use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        fi_path = os.path.join(OUTPUTS_DIR, "feature_importance.png")
        if os.path.exists(fi_path):
            st.image(fi_path, caption="Feature Importance", use_container_width=True)
    with col4:
        corr_path = os.path.join(OUTPUTS_DIR, "correlation_heatmap.png")
        if os.path.exists(corr_path):
            st.image(corr_path, caption="Feature Correlation Heatmap", use_container_width=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    st.write("**Additional Exploratory Data Analysis**")
    col5, col6 = st.columns(2)
    with col5:
        cd_path = os.path.join(OUTPUTS_DIR, "class_distribution.png")
        if os.path.exists(cd_path):
            st.image(cd_path, caption="Class Distribution", use_container_width=True)
    with col6:
        hist_path = os.path.join(OUTPUTS_DIR, "histograms.png")
        if os.path.exists(hist_path):
            st.image(hist_path, caption="Feature Histograms", use_container_width=True)

    box_path = os.path.join(OUTPUTS_DIR, "boxplots.png")
    if os.path.exists(box_path):
        st.image(box_path, caption="Feature Boxplots by Outcome", use_container_width=True)

    pair_path = os.path.join(OUTPUTS_DIR, "pairplot.png")
    if os.path.exists(pair_path):
        st.image(pair_path, caption="Pair Plot of Key Features", use_container_width=True)


def page_about() -> None:
    st.subheader("ℹ️ About This Project")

    st.markdown(
        """
        ### Project Description
        The **Clinical Disease Diagnostics Engine** is an end-to-end machine learning
        system that estimates a patient's risk of diabetes using routine clinical
        measurements. It is designed as a clinical decision-support prototype and is
        **not** a certified diagnostic device.

        ### Algorithms Used
        - **Support Vector Machine (SVM)** — RBF kernel, probabilistic output
        - **Random Forest Classifier** — ensemble of decision trees
        - **XGBoost Classifier** — gradient-boosted decision trees

        The engine automatically trains all three models and selects the best
        performer based on **F1 Score** (ties broken by **ROC-AUC**).

        ### Dataset Information
        Based on the **Pima Indians Diabetes Dataset**: 768 patient records with
        8 clinical features (Pregnancies, Glucose, Blood Pressure, Skin Thickness,
        Insulin, BMI, Diabetes Pedigree Function, Age) and a binary outcome label.

        ### Workflow
        1. Automatic data quality checks (missing values, duplicates)
        2. Cleaning, imputation, and feature scaling
        3. 70 / 15 / 15 train / validation / test split (stratified)
        4. SMOTE oversampling on the training set (if imbalanced)
        5. Training and comparison of SVM, Random Forest, and XGBoost
        6. Automatic best-model selection and persistence
        7. Interactive risk prediction via this dashboard

        ### Developer Section
        Built as a full-stack ML reference project demonstrating production-quality
        preprocessing, model comparison, evaluation, and deployment practices.

        ---
        **Disclaimer:** This tool is for educational and research purposes only and
        should never replace professional medical advice, diagnosis, or treatment.
        """
    )


# --------------------------------------------------------------------------- #
# Main app
# --------------------------------------------------------------------------- #
def main() -> None:
    render_header()

    with st.sidebar:
        st.markdown("## 🏥 Navigation")
        page = st.radio(
            "Go to",
            ["Patient Information", "Prediction", "Model Performance", "About"],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown("**Status**")
        if artifacts_available():
            st.success("Model trained ✅")
        else:
            st.error("Model not trained ❌")
        st.caption("Run `python main.py` to (re)train models.")

    df = load_dataset()

    if page == "Patient Information":
        page_patient_information(df)
    elif page == "Prediction":
        page_prediction()
    elif page == "Model Performance":
        page_model_performance()
    elif page == "About":
        page_about()


if __name__ == "__main__":
    main()
