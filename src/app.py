import streamlit as st
import pandas as pd
import joblib

from pathlib import Path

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

    section[data-testid="stSidebar"] {
        background-color: #25234a;
    }

    section[data-testid="stSidebar"] * {
        color: white;
    }

    div.stButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        background-color: #6554c0;
        color: white;
        border-radius: 8px;
        border: none;
        font-weight: 600;
    }

    div.stButton > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover {
        background-color: #5141a5;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "customer_churn_pipeline.pkl"

DATA_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# Load customer dataset
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    ).fillna(0)

    return df


# Load trained machine learning model
@st.cache_resource
def load_model():
    artifacts = joblib.load(MODEL_PATH)

    return artifacts["model"], artifacts["threshold"]


df = load_data()
model, threshold = load_model()

# Sidebar navigation
with st.sidebar:
    st.markdown("## RetentionIQ")
    st.caption("Customer Analytics Platform")

    st.divider()

    selected_page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Churn Analytics",
            "Predict Churn",
            "Model Insights"
        ]
    )

    st.divider()

    st.caption("MACHINE LEARNING")
    st.write("XGBoost Classification Model")
    st.caption(f"Decision threshold: {threshold:.0%}")

# Overview page
if selected_page == "Overview":

    st.title("Customer Retention Overview")
    st.caption(
        "Historical customer data and retention performance insights."
    )

    st.divider()

    # Calculate key business metrics
    total_customers = len(df)
    churned_customers = (df["Churn"] == "Yes").sum()
    retained_customers = (df["Churn"] == "No").sum()

    churn_rate = (churned_customers / total_customers) * 100
    retention_rate = (retained_customers / total_customers) * 100

    # KPI cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "Churned Customers",
        f"{churned_customers:,}"
    )

    col3.metric(
        "Churn Rate",
        f"{churn_rate:.2f}%"
    )

    col4.metric(
        "Retention Rate",
        f"{retention_rate:.2f}%"
    )

    st.divider()

    # Customer distribution
    st.subheader("Customer Distribution")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("**Customer Status**")

        customer_distribution = (
            df["Churn"]
            .value_counts()
            .rename(index={
                "No": "Retained",
                "Yes": "Churned"
            })
        )

        st.bar_chart(customer_distribution)

    with chart_col2:
        st.markdown("**Customer Overview**")

        st.write(
            f"**{retention_rate:.2f}%** of customers are retained."
        )

        st.progress(retention_rate / 100)

        st.write(
            f"**{churn_rate:.2f}%** of customers have churned."
        )

        st.progress(churn_rate / 100)

    st.divider()

    st.caption(
        "Source: Historical Telco Customer Churn dataset "
        "(7,043 customer records)."
    )


# Churn Analytics page
elif selected_page == "Churn Analytics":

    st.title("Churn Analytics")
    st.caption(
        "Explore customer churn patterns across different service "
        "and account characteristics."
    )

    st.divider()

    # Churn by contract type
    st.subheader("Churn by Contract Type")

    contract_churn = (
        df.groupby("Contract", observed=True)["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .sort_values(ascending=False)
    )

    st.bar_chart(contract_churn)

    st.divider()

    # Churn by internet service
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Churn by Internet Service")

        internet_churn = (
            df.groupby("InternetService", observed=True)["Churn"]
            .apply(lambda x: (x == "Yes").mean() * 100)
            .sort_values(ascending=False)
        )

        st.bar_chart(internet_churn)

    with col2:
        st.subheader("Churn by Payment Method")

        payment_churn = (
            df.groupby("PaymentMethod", observed=True)["Churn"]
            .apply(lambda x: (x == "Yes").mean() * 100)
            .sort_values(ascending=False)
        )

        st.bar_chart(payment_churn)

    st.divider()

    # Churn by tenure
    st.subheader("Churn by Customer Tenure")

    df["Tenure Group"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=[
            "0–12 months",
            "13–24 months",
            "25–48 months",
            "49–72 months"
        ]
    )

    tenure_churn = (
        df.groupby("Tenure Group", observed=True)["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
    )

    st.bar_chart(tenure_churn)

    st.caption(
        "Churn rates represent the percentage of customers "
        "within each category who have churned."
    )

# Predict Churn page
elif selected_page == "Predict Churn":

    st.title("Customer Churn Prediction")
    st.caption(
        "Enter customer details to estimate their likelihood of churn."
    )

    st.divider()

    st.info(
        f"Customers with a predicted churn probability of "
        f"{threshold:.0%} or higher are classified as likely to churn."
    )

    with st.form("customer_prediction_form"):

        st.subheader("Personal Information")

        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior_citizen = st.selectbox("Senior Citizen", [0, 1])
            partner = st.selectbox("Has Partner?", ["Yes", "No"])
            dependents = st.selectbox("Has Dependents?", ["Yes", "No"])
            tenure = st.number_input(
                "Tenure (months)", min_value=0, max_value=72, value=12
            )

        with col2:
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox(
                "Multiple Lines", ["Yes", "No", "No phone service"]
            )
            internet_service = st.selectbox(
                "Internet Service", ["DSL", "Fiber optic", "No"]
            )

        st.divider()
        st.subheader("Services and Subscriptions")

        col1, col2 = st.columns(2)

        with col1:
            online_security = st.selectbox(
                "Online Security", ["Yes", "No", "No internet service"]
            )
            online_backup = st.selectbox(
                "Online Backup", ["Yes", "No", "No internet service"]
            )
            device_protection = st.selectbox(
                "Device Protection", ["Yes", "No", "No internet service"]
            )

        with col2:
            tech_support = st.selectbox(
                "Tech Support", ["Yes", "No", "No internet service"]
            )
            streaming_tv = st.selectbox(
                "Streaming TV", ["Yes", "No", "No internet service"]
            )
            streaming_movies = st.selectbox(
                "Streaming Movies", ["Yes", "No", "No internet service"]
            )

        st.divider()
        st.subheader("Contract and Billing")

        col1, col2 = st.columns(2)

        with col1:
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )
            paperless_billing = st.selectbox(
                "Paperless Billing", ["Yes", "No"]
            )

        with col2:
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

        st.divider()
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

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            type="primary",
            use_container_width=True
        )

    if submitted:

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

        st.divider()
        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Churn Probability",
                f"{churn_probability:.2%}"
            )

        with col2:
            st.metric(
                "Decision Threshold",
                f"{threshold:.0%}"
            )

        st.progress(float(churn_probability))

        if prediction == 1:
            st.error("**Likely to Churn**")
            st.write(
                "The model identifies this customer as a potential "
                "churn risk."
            )
        else:
            st.success("**Likely to Stay**")
            st.write(
                "The model predicts that this customer is likely "
                "to remain with the service."
            )

# Model Insights page
elif selected_page == "Model Insights":

    st.title("Model Performance & Insights")
    st.caption(
        "Evaluation results and feature importance of the final XGBoost model."
    )

    st.divider()

    # Model performance metrics
    st.subheader("Model Performance")

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Accuracy", "78.07%")
    col2.metric("Precision", "57.02%")
    col3.metric("Recall", "70.59%")
    col4.metric("F1-Score", "63.08%")
    col5.metric("ROC-AUC", "84.52%")

    st.caption(
        "Metrics are from the final evaluation using a classification "
        "threshold of 35%."
    )

    st.divider()

    # Confusion matrix
    st.subheader("Confusion Matrix")

    confusion_matrix = pd.DataFrame(
        [[836, 199], [110, 264]],
        index=["Actual: Stayed", "Actual: Churned"],
        columns=["Predicted: Stayed", "Predicted: Churned"]
    )

    st.dataframe(
        confusion_matrix,
        use_container_width=True
    )

    st.markdown("""
    **How to interpret these results:**

    - **836** customers who stayed were correctly identified.
    - **264** customers who churned were correctly identified.
    - **199** customers who stayed were incorrectly flagged as churn risks.
    - **110** customers who churned were missed by the model.
    """)

    st.divider()

    # Feature importance
    st.subheader("Important Churn Prediction Features")

    xgb_classifier = model.named_steps["classifier"]

    feature_names = model.named_steps[
        "preprocessor"
    ].get_feature_names_out()

    feature_importance = pd.Series(
        xgb_classifier.feature_importances_,
        index=feature_names
    ).sort_values(ascending=False).head(10)

    feature_importance.index = (
        feature_importance.index
        .str.replace("cat__", "", regex=False)
        .str.replace("num__", "", regex=False)
        .str.replace("_", " ", regex=False)
    )

    st.bar_chart(feature_importance)

    st.caption(
        "Feature importance indicates how much each feature contributes "
        "to the model's predictions. It does not establish causation."
    )

    st.divider()

    st.subheader("Model Information")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Algorithm:** XGBoost Classifier")
        st.write("**Number of estimators:** 200")
        st.write("**Maximum tree depth:** 3")

    with col2:
        st.write("**Learning rate:** 0.03")
        st.write("**Classification threshold:** 35%")
        st.write("**Input features:** 19")
