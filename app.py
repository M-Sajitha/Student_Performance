import streamlit as st
import pickle
import numpy as np

# -----------------------------
# Load Model and Scaler
# -----------------------------
with open("lasso_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Student Performance Prediction")
st.write("Predict the Performance Index using Lasso Regression.")

st.divider()

# -----------------------------
# User Inputs
# -----------------------------
hours = st.number_input(
    "Hours Studied",
    min_value=0,
    max_value=24,
    value=6
)

previous_score = st.number_input(
    "Previous Scores",
    min_value=0,
    max_value=100,
    value=80
)

extra = st.selectbox(
    "Extracurricular Activities",
    ["Yes", "No"]
)

sleep = st.number_input(
    "Sleep Hours",
    min_value=0,
    max_value=24,
    value=8
)

papers = st.number_input(
    "Sample Question Papers Practiced",
    min_value=0,
    max_value=20,
    value=5
)

# Convert Yes/No to 1/0
extra = 1 if extra == "Yes" else 0

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict Performance"):

    sample = np.array([[hours,
                        previous_score,
                        extra,
                        sleep,
                        papers]])

    sample_scaled = scaler.transform(sample)

    prediction = model.predict(sample)

    st.success(f"Predicted Performance Index: **{prediction[0]:.2f}**")
