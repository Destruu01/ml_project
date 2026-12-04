"""Tests unitaires de l'API."""

import os
import sys

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as app_module  # noqa: E402
from model_pipeline import prepare_data, train_model  # noqa: E402
from tests.test_model_pipeline import make_csv  # noqa: E402

CLIENT = {
    "CreditScore": 650,
    "Gender": 1,
    "Age": 42,
    "Tenure": 3,
    "Balance": 60000.0,
    "NumOfProducts": 2,
    "HasCrCard": 1,
    "IsActiveMember": 0,
    "EstimatedSalary": 75000.0,
}


def test_predict_route(tmp_path):
    csv = tmp_path / "data.csv"
    make_csv(csv)
    x_train, _, y_train, _ = prepare_data(str(csv))
    app_module.model = train_model(x_train, y_train, n_estimators=5)
    response = TestClient(app_module.app).post("/predict", json=CLIENT)
    assert response.status_code == 200
    assert response.json()["prediction"] in (0, 1)


def test_predict_invalid_input():
    response = TestClient(app_module.app).post("/predict", json={"Age": 42})
    assert response.status_code == 422


def test_predict_without_model():
    app_module.model = None
    response = TestClient(app_module.app).post("/predict", json=CLIENT)
    assert response.status_code == 503
