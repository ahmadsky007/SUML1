import os
import sys
import streamlit as st

# Environment Setup
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if _CURRENT_DIR not in sys.path:
    sys.path.append(_CURRENT_DIR)

from predict import predict

# UI Layout
st.set_page_config(page_title="Iris Species Predictor", page_icon="🌸")

st.title("Iris Species Predictor")
st.write(
    "This web application predicts the species of an Iris flower based on its measurements in centimeters."
)

st.write("---")
st.subheader("Flower Measurements")

# Feature Inputs
sepal_length = st.number_input(
    "Sepal length (cm)",
    min_value=0.0,
    max_value=15.0,
    value=5.1,
    step=0.1,
    format="%.2f",
    key="sepal_length",
)

sepal_width = st.number_input(
    "Sepal width (cm)",
    min_value=0.0,
    max_value=10.0,
    value=3.5,
    step=0.1,
    format="%.2f",
    key="sepal_width",
)

petal_length = st.number_input(
    "Petal length (cm)",
    min_value=0.0,
    max_value=10.0,
    value=1.4,
    step=0.1,
    format="%.2f",
    key="petal_length",
)

petal_width = st.number_input(
    "Petal width (cm)",
    min_value=0.0,
    max_value=10.0,
    value=0.2,
    step=0.1,
    format="%.2f",
    key="petal_width",
)

st.write("---")

# Prediction
if st.button("Predict"):
    features = [sepal_length, sepal_width, petal_length, petal_width]
    predicted_species = predict(features)
    st.success(f"Predicted species: **{predicted_species}**")
