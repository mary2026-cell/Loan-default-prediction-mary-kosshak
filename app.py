
import streamlit as st
import joblib
import pandas as pd

# ==========================================
# LOAN DEFAULT PREDICTION SYSTEM
# ==========================================

st.set_page_config(
    page_title="Loan Default Prediction System",
    page_icon="🏦",
    layout="wide"
)

# Load saved model and columns
@st.cache_resource
def load_model():
    model = joblib.load("loan_default_model.pkl")
    model_columns = joblib.load("model_columns.pkl")
    return model, model_columns

model, model_columns = load_model()
# Expected columns used during model training
expected_columns = [
    'Age',
    'Income',
    'LoanAmount',
    'CreditScore',
    'MonthsEmployed',
    'NumCreditLines',
    'InterestRate',
    'LoanTerm',
    'DTIRatio',
    'Education_High School',
    "Education_Master's",
    'Education_PhD',
    'EmploymentType_Part-time',
    'EmploymentType_Self-employed',
    'EmploymentType_Unemployed',
    'MaritalStatus_Married',
    'MaritalStatus_Single',
    'HasMortgage_Yes',
    'HasDependents_Yes',
    'LoanPurpose_Business',
    'LoanPurpose_Education',
    'LoanPurpose_Home',
    'LoanPurpose_Other',
    'HasCoSigner_Yes'
]

# Page styling
st.markdown("""
<style>
.stApp {
    background-color: #F0F4FA;
}

h1 {
    color: #123F70;
}

div.stButton > button {
    background-color: #123F70;
    color: white;
    border-radius: 8px;
    height: 45px;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #071B33;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# Header
st.title("🏦 Loan Default Prediction System")

st.write(
    "This application predicts the likelihood of a borrower "
    "defaulting on a loan using a trained Machine Learning model."
)

st.divider()

# Sidebar
st.sidebar.title("About This Project")
st.sidebar.write(
    "This project uses a Random Forest classification model "
    "to predict loan default risk."
)

st.sidebar.info(
    "Enter the applicant's information and click Predict "
    "to view the model's result."
)

# Applicant information
st.subheader("Applicant Information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=30
    )

    income = st.number_input(
        "Annual Income",
        min_value=0,
        value=50000
    )

    loan_amount = st.number_input(
        "Loan Amount",
        min_value=0,
        value=10000
    )

    credit_score = st.number_input(
        "Credit Score",
        min_value=300,
        max_value=850,
        value=650
    )

    months_employed = st.number_input(
        "Months Employed",
        min_value=0,
        value=24
    )

    num_credit_lines = st.number_input(
        "Number of Credit Lines",
        min_value=0,
        value=2
    )

    interest_rate = st.number_input(
        "Interest Rate",
        min_value=0.0,
        value=10.0
    )

    loan_term = st.number_input(
        "Loan Term (Months)",
        min_value=1,
        value=36
    )

with col2:
    dti_ratio = st.number_input(
        "Debt-to-Income Ratio",
        min_value=0.0,
        max_value=1.0,
        value=0.3
    )

    education = st.selectbox(
        "Education",
        ["Bachelor's", "High School", "Master's", "PhD"]
    )

    employment_type = st.selectbox(
        "Employment Type",
        ["Full-time", "Part-time", "Self-employed", "Unemployed"]
    )

    marital_status = st.selectbox(
        "Marital Status",
        ["Single", "Married", "Divorced"]
    )

    has_mortgage = st.selectbox(
        "Has Mortgage?",
        ["Yes", "No"]
    )

    has_dependents = st.selectbox(
        "Has Dependents?",
        ["Yes", "No"]
    )

    loan_purpose = st.selectbox(
        "Loan Purpose",
        ["Business", "Education", "Home", "Other", "Auto"]
    )

    has_cosigner = st.selectbox(
        "Has Co-Signer?",
        ["Yes", "No"]
    )

st.divider()

# Prediction button
if st.button("Predict Loan Default"):

    # Collect applicant information
    input_data = {
        "Age": age,
        "Income": income,
        "LoanAmount": loan_amount,
        "CreditScore": credit_score,
        "MonthsEmployed": months_employed,
        "NumCreditLines": num_credit_lines,
        "InterestRate": interest_rate,
        "LoanTerm": loan_term,
        "DTIRatio": dti_ratio,
        "Education": education,
        "EmploymentType": employment_type,
        "MaritalStatus": marital_status,
        "HasMortgage": has_mortgage,
        "HasDependents": has_dependents,
        "LoanPurpose": loan_purpose,
        "HasCoSigner": has_cosigner
    }

    input_df = pd.DataFrame([input_data])

    # Convert categorical information into numerical columns
    input_encoded = pd.get_dummies(
        input_df,
        drop_first=True
    )

    # Match the training columns
input_encoded = input_encoded.reindex(
    columns=expected_columns,
    fill_value=0
)

    # Make prediction
    prediction = model.predict(input_encoded)[0]

    # Get probability
    probability = model.predict_proba(input_encoded)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ High Risk: The model predicts loan default.")
    else:
        st.success("✅ Lower Risk: The model predicts no loan default.")

    st.metric(
        label="Predicted Default Probability",
        value=f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

    st.caption(
        "The probability is the model's estimated likelihood of default, "
        "not a guarantee of what will happen."
    )

# Footer
st.divider()

st.caption(
    "Loan Default Prediction System | Machine Learning Project"
)

st.caption(
    "Educational demonstration only. This prediction should not be "
    "used as the sole basis for real lending decisions."
)
