import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
    .stApp {
        background-color: #f5f6fa;
    }

    h1 {
        color: #25234a;
        font-weight: 800;
    }

    h2, h3 {
        color: #35345f;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #e5e5ef;
        padding: 20px;
        border-radius: 12px;
    }

    div.stButton > button {
        background-color: #6554c0;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 24px;
        font-weight: 600;
    }

    div.stButton > button:hover {
        background-color: #5141a5;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Application title
st.markdown("""
    <div style="padding: 10px 0 25px 0;">
        <p style="color: #6554c0; font-size: 13px;
                  font-weight: 700; letter-spacing: 2px;">
            MACHINE LEARNING • CUSTOMER ANALYTICS
        </p>
        <h1 style="font-size: 38px; margin-bottom: 8px;">
            Customer Churn Prediction
        </h1>
        <p style="color: #73738a; font-size: 16px;">
            Predict customer retention risk using an XGBoost
            machine learning model.
        </p>
    </div>
""", unsafe_allow_html=True)

st.divider()

import joblib
from pathlib import Path

# Locate the saved model
MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "customer_churn_pipeline.pkl"
)

# Load model and threshold
@st.cache_resource
def load_model():
    artifacts = joblib.load(MODEL_PATH)
    return artifacts["model"], artifacts["threshold"]


model, threshold = load_model()

st.success("Machine learning model loaded successfully!")

st.header("Customer Profile")
st.caption("Enter the customer's personal and account details.")

st.subheader("Personal Information")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior_citizen = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Has Partner?", ["Yes", "No"])
    dependents = st.selectbox("Has Dependents?", ["Yes", "No"])
    tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["Yes", "No", "No phone service"]
    )
    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

st.subheader("Services and Subscriptions")
st.caption("Select the services currently used by the customer.")

with col2:
    online_security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )
    online_backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )
    device_protection = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )
    tech_support = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )
    streaming_tv = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"]
    )
    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )
    st.subheader("Contract and Billing")
    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )
    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )
    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

st.subheader("Billing Information")

col1, col2 = st.columns(2)

with col1:
    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        max_value=200.0,
        value=70.0,
        step=1.0
    )

with col2:
    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        max_value=10000.0,
        value=840.0,
        step=10.0
    )

# Churn prediction functionality

import pandas as pd

st.divider()

st.header("Churn Prediction")

st.caption(
    "The XGBoost model analyses customer information "
    "and estimates the likelihood of churn."
)

st.info(
    "A customer is classified as likely to churn "
    "when the predicted probability reaches 35% or higher."
)

if st.button("Predict Customer Churn", type="primary"):

    customer_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }])

    churn_probability = model.predict_proba(customer_data)[0][1]

    prediction = int(churn_probability >= threshold)

    st.subheader("Prediction Results")

    if prediction == 1:
        result_text = "Likely to Churn"
        result_color = "#dc3545"
        result_background = "#fff0f0"
        result_message = "This customer has been identified as a potential churn risk."
    else:
        result_text = "Likely to Stay"
        result_color = "#198754"
        result_background = "#eaf7ef"
        result_message = "This customer is predicted to remain with the service."

    st.markdown(f"""
        <div style="
            background: {result_background};
            border-left: 6px solid {result_color};
            padding: 22px;
            border-radius: 10px;
            margin-bottom: 20px;
        ">
            <h2 style="color: {result_color}; margin: 0;">
                {result_text}
            </h2>
            <p style="color: #555; margin-top: 8px;">
                {result_message}
            </p>
        </div>
    """, unsafe_allow_html=True)

    st.metric(
        "Predicted Churn Probability",
        f"{churn_probability * 100:.2f}%"
    )

    st.progress(float(churn_probability))

    st.caption(
        f"Classification threshold: {threshold:.2f} "
        "(35% probability)"
    )