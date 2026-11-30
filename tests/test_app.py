import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.predict import predict


def test_prediction_returns_valid_class():
    features = [5.1, 3.5, 1.4, 0.2]
    result = predict(features)
    assert isinstance(result, str)
    assert result in {"Setosa", "Versicolor", "Virginica"}
