import os
import joblib

# Load Model
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_CURRENT_DIR)
_MODEL_PATH = os.path.join(_CURRENT_DIR, "model.joblib")

if not os.path.exists(_MODEL_PATH):
    _MODEL_PATH = os.path.join(_PROJECT_ROOT, "model.joblib")
    if not os.path.exists(_MODEL_PATH):
        _MODEL_PATH = "model.joblib"

MODEL_PATH = _MODEL_PATH
model = joblib.load(MODEL_PATH)
CLASS_NAMES = ["Setosa", "Versicolor", "Virginica"]


# Prediction Function
def predict(features):
    prediction = model.predict([features])[0]
    return CLASS_NAMES[int(prediction)]
