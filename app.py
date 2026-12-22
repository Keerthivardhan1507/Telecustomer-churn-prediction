import streamlit as st

from src.pipeline.predict_pipeline import PredictPipeline, customer_profile

st.set_page_config(page_title="Telecom churn", page_icon="📶")


@st.cache_resource
def load_pipeline():
    return PredictPipeline()


st.caption("TELECOM  /  CUSTOMER RETENTION")
st.title("Customer churn predictor")
st.write("Change a plan detail to see how the model scores the customer.")

with st.container(border=True):
    left, right = st.columns(2)
    contract = left.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    payment = right.selectbox("Payment method", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)",
        "Credit card (automatic)",
    ])
    internet = st.radio("Internet service", ["Fiber optic", "DSL", "No"], horizontal=True)
    left, right = st.columns(2)
    security = left.checkbox("Online security", disabled=internet == "No")
    support = right.checkbox("Tech support", disabled=internet == "No")
    if internet == "No":
        st.caption("Internet add-ons are excluded for this plan.")

profile = customer_profile(contract, payment, internet,
                           "Yes" if security else "No", "Yes" if support else "No")
score = load_pipeline().churn_scores(profile)[0]
with st.container(border=True):
    left, right = st.columns(2)
    left.metric("Prediction", "Churn" if score > 0.5 else "Stay")
    right.metric("Churn score", f"{score:.1%}")
    st.progress(float(score))
    st.caption("Scores above 50% predict churn. The model trained on rebalanced data, "
               "so the score is not a calibrated probability of leaving.")
