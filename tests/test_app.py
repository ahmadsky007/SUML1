import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app.predict as predict_module
from app.predict import predict


def test_prediction_returns_valid_class():
    features = [5.1, 3.5, 1.4, 0.2]
    result = predict(features)
    assert isinstance(result, str)
    assert result in {"Setosa", "Versicolor", "Virginica"}


def test_app_uses_app_model_joblib():
    expected_path = (PROJECT_ROOT / "app" / "model.joblib").resolve()
    assert expected_path.exists()
    assert Path(predict_module.MODEL_PATH).resolve() == expected_path


def test_model_meta_has_required_fields():
    meta_path = PROJECT_ROOT / "app" / "model_meta.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    assert isinstance(meta.get("best_model"), str) and meta["best_model"]
    assert isinstance(meta.get("mlflow_run_id"), str) and meta["mlflow_run_id"]
    assert isinstance(meta.get("version"), str) and meta["version"]

    metrics = meta.get("metrics")
    assert isinstance(metrics, dict)
    assert isinstance(metrics.get("accuracy"), (int, float))
    assert isinstance(metrics.get("f1_macro"), (int, float))
