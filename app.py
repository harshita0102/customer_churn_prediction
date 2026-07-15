import streamlit as st
import joblib
import pandas as pd

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load("models/churn_model.pkl")

# -----------------------------
# Header
# -----------------------------
st.title("📊 Customer Churn Prediction")
st.write(
    "Predict whether a telecom customer is likely to **Stay** or **Churn** using a Machine Learning model."
)

st.divider()

# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.header("📌 About Project")

    st.write("""
This project predicts customer churn using:

- Random Forest Classifier
- Feature Engineering
- Scikit-learn
- Streamlit
- Python
""")

    st.success("Created by Harshita Agarwal")

# -----------------------------
# User Inputs
# -----------------------------
st.subheader("Enter Customer Details")

tenure = st.slider(
    "Tenure (Months)",
    0,
    72,
    24
)

monthly = st.number_input(
    "Monthly Charges",
    min_value=0.0,
    max_value=200.0,
    value=75.0
)

total = st.number_input(
    "Total Charges",
    min_value=0.0,
    max_value=10000.0,
    value=1800.0
)

# -----------------------------
# Feature Engineering
# -----------------------------
avg = monthly / (tenure + 1)

long_term = 1 if tenure > 24 else 0

high_bill = 1 if monthly > 70 else 0

# -----------------------------
# Input Data
# -----------------------------
sample = pd.DataFrame([{
    "gender": 0,
    "SeniorCitizen": 0,
    "Partner": 1,
    "Dependents": 0,
    "tenure": tenure,
    "PhoneService": 1,
    "MultipleLines": 0,
    "InternetService": 1,
    "OnlineSecurity": 0,
    "OnlineBackup": 1,
    "DeviceProtection": 1,
    "TechSupport": 0,
    "StreamingTV": 1,
    "StreamingMovies": 1,
    "Contract": 0,
    "PaperlessBilling": 1,
    "PaymentMethod": 2,
    "MonthlyCharges": monthly,
    "TotalCharges": total,
    "AvgChargePerMonth": avg,
    "LongTermCustomer": long_term,
    "HighBill": high_bill
}])

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔍 Predict Churn", use_container_width=True):

    prediction = model.predict(sample)

    probability = model.predict_proba(sample)

    confidence = max(probability[0]) * 100

    st.divider()

    st.subheader("Prediction Result")

    if prediction[0] == 1:

        st.error("⚠ Customer is likely to Churn")

    else:

        st.success("✅ Customer is likely to Stay")

    st.metric(
        label="Prediction Confidence",
        value=f"{confidence:.2f}%"
    )

    st.progress(confidence/100)

    st.subheader("Business Insight")

    if prediction[0] == 1:

        st.warning("""
### Recommended Action

- Offer loyalty discount
- Provide premium customer support
- Suggest annual subscription
- Contact customer proactively
""")

    else:

        st.info("""
### Customer Status

- Low churn risk
- Continue engagement
- Recommend premium services
""")

st.divider()

st.caption("Built using Python • Scikit-learn • Streamlit")