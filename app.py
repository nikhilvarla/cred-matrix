
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Cred Matrix | Loan Prediction",
    page_icon="🏦",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("cred_matrix_model.pkl")

model = load_model()

# Custom styling
st.markdown("""
<style>
    .main {
        background-color: #f5f7fb;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .main-title {
        font-size: 38px;
        font-weight: 800;
        color: #17365d;
        text-align: center;
    }

    .sub-title {
        text-align: center;
        color: #64748b;
        font-size: 16px;
        margin-bottom: 30px;
    }

    div.stButton > button {
        background-color: #1d4ed8;
        color: white;
        border-radius: 8px;
        height: 48px;
        font-weight: bold;
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)


# Header
st.markdown(
    '<div class="main-title">🏦 CRED MATRIX</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'AI-Powered Loan Approval Prediction System'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

st.info(
    "Enter the applicant's information below to generate "
    "a loan approval prediction."
)


# Application form
with st.form("loan_application"):

    st.subheader("1. Personal Information")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Age",
            min_value=21,
            max_value=100,
            value=30
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        marital_status = st.selectbox(
            "Marital Status",
            ["Single", "Married"]
        )

        education = st.selectbox(
            "Education Level",
            ["Graduate", "Not Graduate"]
        )

    with col2:
        dependents = st.number_input(
            "Number of Dependents",
            min_value=0,
            max_value=20,
            value=1
        )

        employment = st.selectbox(
            "Employment Status",
            [
                "Salaried",
                "Self-employed",
                "Contract",
                "Unemployed"
            ]
        )

        employer = st.selectbox(
            "Employer Category",
            [
                "Private",
                "Government",
                "MNC",
                "Business",
                "Unemployed"
            ]
        )

        property_area = st.selectbox(
            "Property Area",
            ["Urban", "Semiurban", "Rural"]
        )

    st.divider()

    st.subheader("2. Financial Information")

    col1, col2 = st.columns(2)

    with col1:
        income = st.number_input(
            "Applicant Income",
            min_value=0.0,
            value=10000.0,
            step=500.0
        )

        co_income = st.number_input(
            "Coapplicant Income",
            min_value=0.0,
            value=5000.0,
            step=500.0
        )

        savings = st.number_input(
            "Savings",
            min_value=0.0,
            value=10000.0,
            step=500.0
        )

    with col2:
        credit_score = st.number_input(
            "Credit Score",
            min_value=300,
            max_value=900,
            value=700
        )

        existing_loans = st.number_input(
            "Existing Loans",
            min_value=0,
            max_value=20,
            value=1
        )

        dti_ratio = st.number_input(
            "DTI Ratio",
            min_value=0.0,
            max_value=1.0,
            value=0.30,
            step=0.01,
            format="%.2f"
        )

    st.divider()

    st.subheader("3. Loan Information")

    col1, col2 = st.columns(2)

    with col1:
        loan_amount = st.number_input(
            "Loan Amount",
            min_value=1.0,
            value=20000.0,
            step=1000.0
        )

        loan_term = st.number_input(
            "Loan Term (Months)",
            min_value=1,
            max_value=360,
            value=48,
            step=12
        )

        loan_purpose = st.selectbox(
            "Loan Purpose",
            [
                "Home",
                "Car",
                "Education",
                "Business",
                "Personal"
            ]
        )

    with col2:
        collateral = st.number_input(
            "Collateral Value",
            min_value=0.0,
            value=25000.0,
            step=1000.0
        )

    st.divider()

    submit = st.form_submit_button(
        "Predict Loan Approval"
    )


# Prediction
if submit:

    # Prepare input data
    input_data = pd.DataFrame([{
        "Applicant_Income": income,
        "Coapplicant_Income": co_income,
        "Employment_Status": employment,
        "Age": age,
        "Marital_Status": marital_status,
        "Dependents": dependents,
        "Credit_Score": credit_score,
        "Existing_Loans": existing_loans,
        "DTI_Ratio": dti_ratio,
        "Savings": savings,
        "Collateral_Value": collateral,
        "Loan_Amount": loan_amount,
        "Loan_Term": loan_term,
        "Loan_Purpose": loan_purpose,
        "Property_Area": property_area,
        "Education_Level": education,
        "Gender": gender,
        "Employer_Category": employer
    }])

    # Get prediction
    prediction = model.predict(input_data)[0]

    # Get approval probability
    probabilities = model.predict_proba(input_data)[0]

    classes = model.named_steps["classifier"].classes_

    yes_index = list(classes).index("Yes")
    approval_probability = probabilities[yes_index] * 100

    st.divider()
    st.subheader("4. Loan Prediction Result")

    if prediction == "Yes":

        st.success("Loan Prediction: APPROVED")

        st.metric(
            "Estimated Approval Probability",
            f"{approval_probability:.2f}%"
        )

    else:

        st.error("Loan Prediction: NOT APPROVED")

        st.metric(
            "Estimated Approval Probability",
            f"{approval_probability:.2f}%"
        )

    st.progress(float(approval_probability / 100))

    st.caption(
        "This result is generated by a Gaussian Naive Bayes "
        "machine learning model. It is a prediction, not an "
        "actual loan approval or rejection decision."
    )


# Footer
st.divider()

st.markdown(
    "<center>© 2026 Cred Matrix | Machine Learning Project</center>",
    unsafe_allow_html=True
)
