import json
import os
import sys
import streamlit as st

# Environment Setup
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if _CURRENT_DIR not in sys.path:
    sys.path.append(_CURRENT_DIR)

from predict import predict

_META_PATH = os.path.join(_CURRENT_DIR, "model_meta.json")


def load_model_meta():
    """Load saved model metadata from app/model_meta.json if available."""
    if not os.path.exists(_META_PATH):
        return None
    try:
        with open(_META_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None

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

st.write("---")
st.subheader("Model Metadata")

meta = load_model_meta()
if meta:
    metrics = meta.get("metrics", {})
    accuracy = metrics.get("accuracy")
    f1_macro = metrics.get("f1_macro")
    acc_str = f"{accuracy:.3f}" if isinstance(accuracy, (int, float)) else "N/A"
    f1_str = f"{f1_macro:.3f}" if isinstance(f1_macro, (int, float)) else "N/A"

    lines = [
        f"Project version: `{meta.get('version', 'N/A')}`",
        f"Best model: **{meta.get('best_model', 'N/A')}**",
        f"MLflow run: `{meta.get('mlflow_run_id', 'N/A')}`",
        f"Accuracy: `{acc_str}` | F1-macro: `{f1_str}`",
    ]
    if meta.get("registered_model_name") and meta.get("registered_model_version"):
        lines.append(
            f"Registry model: `{meta['registered_model_name']}` (Version `{meta['registered_model_version']}`)"
        )
    st.markdown("  \n".join(lines))
else:
    st.info("Model metadata not found. Run `python train_model.py` to generate `app/model_meta.json`.")

st.markdown("[Open MLflow UI](http://localhost:5000)")
