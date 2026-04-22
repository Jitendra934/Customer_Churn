import streamlit as st
import pandas as pd
import joblib

# Load pipeline
pipeline = joblib.load("churn_pipeline.pkl")

THRESHOLD = 0.3

# UI
st.set_page_config(page_title="Churn Predictor")
st.title("Customer Churn Prediction")

st.sidebar.header("Customer Features")

# --- INPUT SECTION ---
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
senior = st.sidebar.selectbox("Senior Citizen", [0, 1])
partner = st.sidebar.selectbox("Partner", ["Yes", "No"])
dependents = st.sidebar.selectbox("Dependents", ["Yes", "No"])

tenure = st.sidebar.slider("Tenure", 0, 72, 12)

phone = st.sidebar.selectbox("Phone Service", ["Yes", "No"])
multiple = st.sidebar.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])

internet = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

online_security = st.sidebar.selectbox("Online Security", ["Yes", "No", "No internet service"])
online_backup = st.sidebar.selectbox("Online Backup", ["Yes", "No", "No internet service"])
device_protection = st.sidebar.selectbox("Device Protection", ["Yes", "No", "No internet service"])
tech_support = st.sidebar.selectbox("Tech Support", ["Yes", "No", "No internet service"])

streaming_tv = st.sidebar.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
streaming_movies = st.sidebar.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

contract = st.sidebar.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperless = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])

payment = st.sidebar.selectbox(
    "Payment Method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
)

monthly = st.sidebar.number_input("Monthly Charges", 0.0, 150.0, 70.0)
total = st.sidebar.number_input("Total Charges", 0.0, 10000.0, 1000.0)

# Create dataframe
input_data = pd.DataFrame({
    'gender': [gender],
    'SeniorCitizen': [senior],
    'Partner': [partner],
    'Dependents': [dependents],
    'tenure': [tenure],
    'PhoneService': [phone],
    'MultipleLines': [multiple],
    'InternetService': [internet],
    'OnlineSecurity': [online_security],
    'OnlineBackup': [online_backup],
    'DeviceProtection': [device_protection],
    'TechSupport': [tech_support],
    'StreamingTV': [streaming_tv],
    'StreamingMovies': [streaming_movies],
    'Contract': [contract],
    'PaperlessBilling': [paperless],
    'PaymentMethod': [payment],
    'MonthlyCharges': [monthly],
    'TotalCharges': [total]
}).copy()

st.write("### Input Summary")
st.write(input_data)

# Prediction
if st.button("Predict"):
    prob = pipeline.predict_proba(input_data)[0][1]

    message = (
        "Suggest offering discounts or long-term plans"
        if prob > THRESHOLD
        else "Customer likely to stay"
    )

    if prob > THRESHOLD:
        st.error(f"High Risk of Churn: {prob:.2%}")
    else:
        st.success(f"Low Risk: {prob:.2%}")

    st.write(message)