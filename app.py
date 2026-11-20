
import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="📊",
    layout="centered"
)

@st.cache_resource
def load_model():
    with open("loan_model_package.pkl", "rb") as file:
        return pickle.load(file)

pkg = load_model()

st.title("Loan Approval Prediction")
st.write(
    "Enter applicant information to estimate the probability "
    "of loan approval using a Logistic Regression model."
)

st.info(
    "This is an educational predictive model, not an actual "
    "lending decision or creditworthiness assessment."
)

st.subheader("Applicant Information")

reason = st.selectbox(
    "Reason for Loan",
    pkg["category_levels"]["Reason"]
)

requested_amount = st.number_input(
    "Requested Loan Amount ($)",
    min_value=0.0,
    value=10000.0,
    step=500.0
)

fico = st.number_input(
    "FICO Score",
    min_value=300,
    max_value=850,
    value=700
)

fico_group = st.selectbox(
    "FICO Score Category",
    pkg["category_levels"]["Fico_Score_group"]
)

employment_status = st.selectbox(
    "Employment Status",
    pkg["category_levels"]["Employment_Status"]
)

employment_sector = st.selectbox(
    "Employment Sector",
    pkg["category_levels"]["Employment_Sector"]
)

monthly_income = st.number_input(
    "Monthly Gross Income ($)",
    min_value=0.0,
    value=5000.0,
    step=100.0
)

housing_payment = st.number_input(
    "Monthly Housing Payment ($)",
    min_value=0.0,
    value=1500.0,
    step=100.0
)

bankruptcy = st.selectbox(
    "Ever Bankrupt or Foreclosed?",
    [0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

lender = st.selectbox(
    "Lender",
    pkg["category_levels"]["Lender"]
)

threshold = st.slider(
    "Classification Threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.05
)

if st.button("Predict Loan Approval", type="primary"):

    applicant = pd.DataFrame([{
        "Reason": reason,
        "Requested_Loan_Amount": requested_amount,
        "FICO_score": fico,
        "Fico_Score_group": fico_group,
        "Employment_Status": employment_status,
        "Employment_Sector": employment_sector,
        "Monthly_Gross_Income": monthly_income,
        "Monthly_Housing_Payment": housing_payment,
        "Ever_Bankrupt_or_Foreclose": bankruptcy,
        "Lender": lender
    }])

    # Use the preprocessing objects saved during training.
    numeric_cols = pkg["numeric_columns"]
    categorical_cols = pkg["categorical_columns"]

    applicant[numeric_cols] = pkg["num_imputer"].transform(
        applicant[numeric_cols]
    )

    applicant[categorical_cols] = pkg["cat_imputer"].transform(
        applicant[categorical_cols]
    )

    encoded = pd.get_dummies(
        applicant,
        columns=categorical_cols,
        drop_first=True,
        dtype=int
    )

    
    # Preserve all categorical levels from model training
    for col in categorical_cols:
        applicant[col] = pd.Categorical(
            applicant[col],
            categories=pkg["category_levels"][col]
        )

    # One-hot encode using the same categories as training
    encoded = pd.get_dummies(
        applicant,
        columns=categorical_cols,
        drop_first=True,
        dtype=int
    )

    # Ensure identical feature names and order
    encoded = encoded.reindex(
        columns=pkg["feature_columns"],
        fill_value=0
    )


    scaled = pkg["scaler"].transform(encoded)

    probability = pkg["model"].predict_proba(scaled)[0, 1]

    prediction = int(probability >= threshold)

    st.divider()
    st.subheader("Prediction Results")

    st.metric(
        "Predicted Approval Probability",
        f"{probability:.2%}"
    )

    if prediction == 1:
        st.success("Model Classification: Approved")
    else:
        st.warning("Model Classification: Not Approved")

    st.caption(
        f"Classification threshold: {threshold:.2f}. "
        "Predictions are estimates based on historical data."
    )
