import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# Set page configuration
st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="💰",
    layout="centered"
)

# Application Title
st.title("💰 Loan Approval Predictor")
st.markdown("""
This interactive app uses a machine learning classifier to predict the probability of loan approval.
Enter the applicant's details below to see the prediction and recommended route.
""")

# Helper function to safely load the model
@st.cache_resource
def load_model():
    model_path = "my_model.pkl"
    if not os.path.exists(model_path):
        st.error(f"Model file '{model_path}' not found! Please run the training notebook to generate it.")
        return None
    with open(model_path, "rb") as f:
        return pickle.load(f)

model = load_model()

if model is not None:
    st.subheader("Applicant Information")

    # Numerical Inputs
    fico_score = st.slider("FICO Score", min_value=300, max_value=850, value=650, step=1)
    monthly_income = st.number_input("Monthly Gross Income ($)", min_value=0.0, max_value=50000.0, value=5000.0, step=100.0)
    monthly_housing = st.number_input("Monthly Housing Payment ($)", min_value=0.0, max_value=20000.0, value=1500.0, step=50.0)

    # Categorical Inputs
    employment_status = st.selectbox(
        "Employment Status",
        options=["Full-Time", "Part-Time", "Unemployed"]
    )

    ever_bankrupt_foreclose = st.selectbox(
        "Ever Bankrupt or Foreclosed?",
        options=["No", "Yes"]
    )

    reason = st.selectbox(
        "Loan Reason",
        options=["Credit Card Refinancing", "Debt Consolidation", "Home Improvement", "Major Purchase", "Cover Unexpected Cost", "Other"]
    )

    lender = st.selectbox(
        "Lender",
        options=["Lender A", "Lender B", "Lender C"]
    )

    # Prediction Button
    if st.button("Predict Approval Status", type="primary"):
        # Construct the raw user input dictionary
        raw_data = {
            'FICO_score': fico_score,
            'Monthly_Gross_Income': monthly_income,
            'Monthly_Housing_Payment': monthly_housing,
            'Ever_Bankrupt_or_Foreclose': 1 if ever_bankrupt_foreclose == "Yes" else 0,
            'Employment_Status_part_time': 1 if employment_status == "Part-Time" else 0,
            'Employment_Status_unemployed': 1 if employment_status == "Unemployed" else 0,
            'Reason_credit_card_refinancing': 1 if reason == "Credit Card Refinancing" else 0,
            'Reason_debt_conslidation': 1 if reason == "Debt Consolidation" else 0,
            'Reason_home_improvement': 1 if reason == "Home Improvement" else 0,
            'Reason_major_purchase': 1 if reason == "Major Purchase" else 0,
            'Reason_other': 1 if reason == "Other" else 0,
            'Lender_B': 1 if lender == "Lender B" else 0,
            'Lender_C': 1 if lender == "Lender C" else 0,
        }

        # Create a DataFrame template matching the exact feature order of X_train
        expected_features = [
            'FICO_score', 'Monthly_Gross_Income', 'Monthly_Housing_Payment',
            'Ever_Bankrupt_or_Foreclose', 'Reason_credit_card_refinancing',
            'Reason_debt_conslidation', 'Reason_home_improvement',
            'Reason_major_purchase', 'Reason_other',
            'Employment_Status_part_time', 'Employment_Status_unemployed',
            'Lender_B', 'Lender_C'
        ]

        # Build a single-row DataFrame using dummy variables not dynamically represented
        # Fill missing expected categorical features with 0
        input_dict = {}
        for feature in expected_features:
            input_dict[feature] = raw_data.get(feature, 0)

        input_df = pd.DataFrame([input_dict])

        # Align model columns
        # If the model has more dummy variables (e.g. sectors), dynamic alignment is run
        model_features = getattr(model, "feature_names_in_", expected_features)
        final_input_df = pd.DataFrame(0, index=[0], columns=model_features)
        for col in model_features:
            if col in input_df.columns:
                final_input_df[col] = input_df[col]

        # Generate Predictions
        prediction = model.predict(final_input_df)[0]
        probability = model.predict_proba(final_input_df)[0][1]

        # Display Results
        st.write("---")
        st.subheader("Prediction Results")

        if prediction == 1:
            st.success(f"🎉 **Approved!** (Likelihood: {probability * 100:.1f}%)")
            st.balloons()
        else:
            st.error(f"❌ **Denied.** (Likelihood of Approval: {probability * 100:.1f}%)")
