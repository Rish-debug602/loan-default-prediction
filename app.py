import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import shap
import matplotlib.pyplot as plt
from scipy.sparse import issparse
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_artifacts():
    model_path = BASE_DIR / "models" / "loan_default_model.pkl"
    threshold_path = BASE_DIR / "models" / "decision_threshold.pkl"

    model = joblib.load(model_path)
    threshold = float(joblib.load(threshold_path))

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Decision threshold must be between 0 and 1.")

    return model, threshold


model, threshold = load_artifacts()

# Extract preprocessing and Random Forest components
preprocessor = model.named_steps["preprocessor"]
rf_model = model.named_steps["classifier"]

# Get processed feature names
feature_names = preprocessor.get_feature_names_out()

# Initialize SHAP explainer
explainer = shap.TreeExplainer(rf_model)

# Load selected decision threshold
st.set_page_config(
    page_title="Loan Default Prediction",
    page_icon="🏦",
    layout="wide"
)

# Banking dashboard styling

st.markdown("""
<style>
    .stApp {
        background-color: #F4F7FB;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1250px;
    }

    h1, h2, h3 {
        color: #16324F;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #DCE5EF;
        padding: 18px;
        border-radius: 12px;
    }

    div[data-testid="stForm"] {
        background-color: white;
        padding: 20px;
        border: 1px solid #DCE5EF;
        border-radius: 12px;
    }

    .stButton > button,
    .stFormSubmitButton > button {
        background-color: #174A78;
        color: white;
        border-radius: 8px;
        border: none;
        font-weight: 600;
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background-color: #23669E;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


st.title("Credit Risk Analytics")
st.caption(
    "Borrower assessment | Machine Learning | Random Forest"
)

st.markdown(
    "**Credit Risk Assessment Platform** — "
    "An educational application for analysing borrower "
    "characteristics and estimating bad-credit probability."
)

st.divider()


# Borrower Information Form

st.header("Borrower Information")

with st.form("borrower_form"):

    st.subheader("1. Personal Information")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=30)
        personal_status = st.selectbox(
            "Personal Status",
            [
                "male : divorced/separated",
                "female : non-single or male : single",
                "male : married/widowed",
                "female : single"
            ]
        )
        housing = st.selectbox("Housing", ["own", "rent", "for free"])
        job = st.selectbox(
            "Job",
            [
                "unemp/unskilled non res",
                "unskilled resident",
                "skilled",
                "high qualif/self emp/mgmt"
            ]
        )

    with col2:
        employment = st.selectbox(
            "Employment Duration",
            ["unemployed", "<1", "1<=X<4", "4<=X<7", ">=7"]
        )
        residence_since = st.selectbox(
            "Years at Current Residence", [1, 2, 3, 4]
        )
        num_dependents = st.selectbox("Number of Dependents", [1, 2])
        own_telephone = st.selectbox("Telephone", ["yes", "none"])
        foreign_worker = st.selectbox("Foreign Worker", ["yes", "no"])

    st.divider()

    st.subheader("2. Loan Information")

    col1, col2 = st.columns(2)

    with col1:
        credit_amount = st.number_input(
            "Credit Amount", min_value=250, max_value=20000, value=3000
        )
        duration = st.number_input(
            "Loan Duration (Months)", min_value=4, max_value=72, value=24
        )
        installment_commitment = st.selectbox(
            "Installment Commitment", [1, 2, 3, 4]
        )

    with col2:
        purpose = st.selectbox(
            "Loan Purpose",
            [
                "new car", "used car", "furniture/equipment",
                "radio/tv", "domestic appliance", "repairs",
                "education", "vacation", "retraining",
                "business", "other"
            ]
        )
        other_parties = st.selectbox(
            "Other Parties", ["none", "co applicant", "guarantor"]
        )

    st.divider()

    st.subheader("3. Credit History and Financial Details")

    col1, col2 = st.columns(2)

    with col1:
        checking_status = st.selectbox(
            "Checking Account Status",
            ["<0", "0<=X<200", ">=200", "no checking"]
        )
        credit_history = st.selectbox(
            "Credit History",
            [
                "no credits/all paid",
                "all paid",
                "existing paid",
                "delayed previously",
                "critical/other existing credit"
            ]
        )
        savings_status = st.selectbox(
            "Savings Status",
            ["<100", "100<=X<500", "500<=X<1000",
             ">=1000", "no known savings"]
        )

    with col2:
        property_magnitude = st.selectbox(
            "Property",
            ["real estate", "life insurance", "car", "no known property"]
        )
        other_payment_plans = st.selectbox(
            "Other Payment Plans", ["bank", "stores", "none"]
        )
        existing_credits = st.selectbox(
            "Number of Existing Credits", [1, 2, 3, 4]
        )

    submitted = st.form_submit_button(
        "Submit Borrower Information",
        use_container_width=True
    )

if submitted:

    borrower_data = {
        "checking_status": checking_status,
        "duration": duration,
        "credit_history": credit_history,
        "purpose": purpose,
        "credit_amount": credit_amount,
        "savings_status": savings_status,
        "employment": employment,
        "installment_commitment": installment_commitment,
        "personal_status": personal_status,
        "other_parties": other_parties,
        "residence_since": residence_since,
        "property_magnitude": property_magnitude,
        "age": age,
        "other_payment_plans": other_payment_plans,
        "housing": housing,
        "existing_credits": existing_credits,
        "job": job,
        "num_dependents": num_dependents,
        "own_telephone": own_telephone,
        "foreign_worker": foreign_worker
    }

    input_df = pd.DataFrame([borrower_data])

    # Predict probability of bad credit (class 1)
    class_labels = list(model.classes_)
    if 1 not in class_labels:
        raise ValueError("The trained model does not contain bad-credit class 1.")

    bad_credit_class_index = class_labels.index(1)
    bad_credit_probability = float(
        model.predict_proba(input_df)[0, bad_credit_class_index]
    )

    # Apply the selected classification threshold
    prediction = int(bad_credit_probability >= threshold)

    # Transform borrower input
    processed_input = preprocessor.transform(input_df)

    # Handle sparse matrices if required
    if issparse(processed_input):
        processed_input = processed_input.toarray()

    processed_input = pd.DataFrame(
        processed_input,
        columns=feature_names
    )

    # Calculate SHAP values
    shap_result = explainer(processed_input)

    # Select the Bad-Credit class; binary and multiclass SHAP formats differ.
    if getattr(shap_result, "values", None) is not None:
        shap_values = shap_result.values
    else:
        shap_values = shap_result

    if getattr(shap_values, "ndim", 0) == 3:
        borrower_shap = shap_result[0, :, bad_credit_class_index]
    else:
        borrower_shap = shap_result[0]

    st.divider()
    st.header("Why did the model make this prediction?")

    # Display individual SHAP waterfall plot
    fig, ax = plt.subplots(figsize=(10, 7))

    shap.plots.waterfall(
        borrower_shap,
        max_display=12,
        show=False
    )

    st.pyplot(fig, clear_figure=True)
    plt.close(fig)

    st.divider()
    st.header("Credit Risk Assessment")

    # KPI cards
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Bad-Credit Probability",
            f"{bad_credit_probability:.2%}"
        )

    with col2:
        st.metric(
            "Classification Threshold",
            f"{threshold:.2%}"
        )

    with col3:
        st.metric(
            "Model",
            "Random Forest"
        )

    # Prediction result
    if prediction == 1:
        st.error("HIGHER RISK CATEGORY — Bad Credit")
        interpretation = (
            "The estimated bad-credit probability exceeds "
            "the selected classification threshold."
        )
    else:
        st.success("LOWER RISK CATEGORY — Good Credit")
        interpretation = (
            "The estimated bad-credit probability is below "
            "the selected classification threshold."
        )

    st.write(interpretation)

    # Probability gauge
    st.subheader("Bad-Credit Probability Gauge")

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=bad_credit_probability * 100,
        number={"suffix": "%"},
        title={"text": "Estimated Bad-Credit Probability"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#174A78"},
            "steps": [
                {"range": [0, threshold * 100],
                 "color": "#DCEFE7"},
                {"range": [threshold * 100, 100],
                 "color": "#F8DFDF"}
            ],
            "threshold": {
                "line": {"color": "#D97706", "width": 4},
                "thickness": 0.8,
                "value": threshold * 100
            }
        }
    ))

    fig.update_layout(
        height=350,
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#16324F"}
    )

    st.plotly_chart(fig, use_container_width=True)

    # Borrower details
    with st.expander("View Borrower Information"):
        st.dataframe(input_df, use_container_width=True)

    st.info(
        "Educational project only. This output is not a "
        "validated regulatory Probability of Default or "
        "an actual lending decision."
    )

    st.success("Borrower information submitted successfully!")
