import pandas as pd
import streamlit as st

from src.pipeline.predict_pipeline import PredictPipeline

st.set_page_config(page_title="Telecom churn", page_icon="📶")


@st.cache_resource
def load_pipeline():
    return PredictPipeline()


pipeline = load_pipeline()
st.caption("TELECOM  /  CUSTOMER RETENTION")
st.title("Customer churn predictor")
st.write("Change the account details to see how the churn score changes.")

with st.container(border=True):
    st.subheader("Account")
    left, right = st.columns(2)
    tenure = left.number_input("Months as a customer", 0, 72, 6)
    charge = right.number_input("Monthly charges ($)", 0.0, value=85.0)
    contract = left.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    payment = right.selectbox("Payment method", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)",
        "Credit card (automatic)",
    ])
    paperless = st.checkbox("Paperless billing", value=True)

    st.subheader("Services")
    left, right = st.columns(2)
    internet = left.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
    phone = right.selectbox("Phone service", ["Single line", "Multiple lines", "No"])
    features = dict(
        tenure=tenure, MonthlyCharges=charge, Contract=contract, PaymentMethod=payment,
        InternetService=internet, PaperlessBilling="Yes" if paperless else "No",
        PhoneService="No" if phone == "No" else "Yes",
        MultipleLines={"Single line": "No", "Multiple lines": "Yes", "No": "No phone service"}[phone],
    )
    for column, name, label in [
        (left, "OnlineSecurity", "Online security"), (right, "TechSupport", "Tech support"),
        (left, "OnlineBackup", "Online backup"), (right, "DeviceProtection", "Device protection"),
        (left, "StreamingTV", "Streaming TV"), (right, "StreamingMovies", "Streaming movies"),
    ]:
        enabled = column.checkbox(label, disabled=internet == "No")
        features[name] = "No internet service" if internet == "No" else ("Yes" if enabled else "No")

if (internet == "Fiber optic" and phone == "No") or (internet == phone == "No"):
    st.warning("Select a phone line for this plan or choose DSL for internet without a phone line.")
    st.stop()

score = pipeline.churn_scores(pd.DataFrame([features]))[0]
with st.container(border=True):
    mode = st.radio("Outreach priority", ["Balanced", "Catch more churners", "Fewer false alarms"],
                    horizontal=True)
    cutoff = {"Balanced": pipeline.threshold, "Catch more churners": 0.30,
              "Fewer false alarms": 0.50}[mode]
    left, right = st.columns(2)
    left.metric("Prediction", "Churn" if score >= cutoff else "Stay")
    right.metric("Churn score", f"{score:.1%}")
    st.progress(float(score))
    st.caption(f"Scores at or above {cutoff:.0%} predict churn. Lower thresholds flag more "
               "customers and increase false alarms.")
