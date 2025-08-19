import streamlit as st
import pandas as pd
import pickle

# --- Page Configuration ---
st.set_page_config(
    page_title="Credit Card Fraud Detector",
    page_icon="💳",
    layout="centered"
)

# --- Load Pipeline and Feature Medians ---


@st.cache_resource
def load_artifacts():
    with open('fraud_pipeline.pkl', 'rb') as f_pipeline:
        pipeline = pickle.load(f_pipeline)
    with open('feature_medians.pkl', 'rb') as f_medians:
        medians = pickle.load(f_medians)
    return pipeline, medians


pipeline, medians = load_artifacts()

# --- App Title and Description ---
st.title("💳 Credit Card Fraud Detector")
st.markdown("Enter transaction details to predict if it's fraudulent.")
st.markdown("---")

# --- User Input in Sidebar ---
st.sidebar.header("Transaction Details")

# Create a dictionary from the medians to hold the input data
input_data = medians.to_dict()

# Create user inputs for the known features
input_data['Time'] = st.sidebar.slider(
    "Time (seconds since first transaction)",
    0, 172792, int(medians['Time'])
)
input_data['Amount'] = st.sidebar.number_input(
    "Transaction Amount ($)",
    min_value=0.0,
    value=float(medians['Amount']),
    format="%.2f"
)

# Optional: Add sliders for a few key 'V' features if you know their importance
st.sidebar.markdown("---")
st.sidebar.write("Modify key anonymized features (optional):")
input_data['V14'] = st.sidebar.slider(
    "Feature V14", -19.21, 10.52, float(medians['V14']))
input_data['V10'] = st.sidebar.slider(
    "Feature V10", -24.58, 23.74, float(medians['V10']))
input_data['V12'] = st.sidebar.slider(
    "Feature V12", -18.68, 7.84, float(medians['V12']))


# --- Prediction Logic ---
if st.button("Analyze Transaction", type="primary"):

    # 1. Convert user input into a DataFrame
    input_df = pd.DataFrame([input_data])

    # 2. Make a prediction (0 for Not Fraud, 1 for Fraud)
    prediction = pipeline.predict(input_df)[0]
    prediction_proba = pipeline.predict_proba(input_df)[0]

    # --- Display the result ---
    st.markdown("---")
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("**Prediction: FRAUDULENT Transaction**")
        st.write(f"Probability of Fraud: **{prediction_proba[1]*100:.2f}%**")
    else:
        st.success("**Prediction: LEGITIMATE Transaction**")
        st.write(
            f"Probability of being Legitimate: **{prediction_proba[0]*100:.2f}%**")

st.markdown("---")
st.info("This app uses a machine learning model trained on credit card transactions to detect potential fraud. The model is based on anonymized features and does not store any personal data. since the features v1-v28 are anonymised, so i am taking the mean of it as for that input so it may not be accurate")
