"""Tests unitaires de model_pipeline.py."""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model_pipeline import (  # noqa: E402
    load_model,
    prepare_data,
    save_model,
    train_model,
)


def make_csv(path, n=50):
    df = pd.DataFrame(
        {
            "RowNumber": range(n),
            "CustomerId": range(n),
            "Surname": ["X"] * n,
            "CreditScore": [600 + i for i in range(n)],
            "Geography": ["France"] * n,
            "Gender": ["Male", "Female"] * (n // 2),
            "Age": [30 + i % 20 for i in range(n)],
            "Tenure": [i % 10 for i in range(n)],
            "Balance": [1000.0 * i for i in range(n)],
            "NumOfProducts": [1 + i % 3 for i in range(n)],
            "HasCrCard": [i % 2 for i in range(n)],
            "IsActiveMember": [(i + 1) % 2 for i in range(n)],
            "EstimatedSalary": [50000.0 + i for i in range(n)],
            "Exited": [i % 2 for i in range(n)],
        }
    )
    df.to_csv(path, index=False)


def test_prepare_data_shapes(tmp_path):
    csv = tmp_path / "data.csv"
    make_csv(csv)
    x_train, x_test, y_train, y_test = prepare_data(str(csv))
    assert len(x_train) == 40 and len(x_test) == 10
    assert "Exited" not in x_train.columns
    assert x_train.shape[1] == 9


def test_train_save_load(tmp_path):
    csv = tmp_path / "data.csv"
    make_csv(csv)
    x_train, x_test, y_train, _ = prepare_data(str(csv))
    model = train_model(x_train, y_train, n_estimators=5)
    path = tmp_path / "m.joblib"
    save_model(model, str(path))
    loaded = load_model(str(path))
    assert list(loaded.predict(x_test)) == list(model.predict(x_test))
