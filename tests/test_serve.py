from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from churn import serve
from churn.config import settings
from churn.train import train


@pytest.fixture(scope="session")
def trained_model_dir(synthetic_data_dir, tmp_path_factory) -> Path:
    """Train once per session so API tests share a real (albeit small) model."""
    d = tmp_path_factory.mktemp("api_model")
    train(data_dir=synthetic_data_dir, output_dir=d, n_iter=2)
    return d


@pytest.fixture
def client(trained_model_dir, monkeypatch):
    monkeypatch.setattr(settings, "models_dir", trained_model_dir)
    serve.get_model.cache_clear()
    return TestClient(serve.app)


@pytest.fixture
def sample_payload() -> dict:
    return {
        "customerID": "TEST0001",
        "BeginDate": "2019-01-15",
        "EndDate": "No",
        "Type": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 65.0,
        "TotalCharges": 780.0,
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "MultipleLines": "No",
    }


def test_health_returns_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_returns_valid_probability(client, sample_payload):
    r = client.post("/predict", json=sample_payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["customerID"] == "TEST0001"
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["predicted_class"] in (0, 1)
    assert body["threshold"] == 0.5


def test_predict_custom_threshold_flips_class(client, sample_payload):
    r_low = client.post("/predict?threshold=0.0", json=sample_payload).json()
    r_high = client.post("/predict?threshold=1.0", json=sample_payload).json()
    # threshold=0.0: any probability >= 0 → class 1 (always positive).
    # threshold=1.0: only prob == 1.0 would be positive → class 0 for any real model.
    assert r_low["predicted_class"] == 1
    assert r_high["predicted_class"] == 0
    # Probability is the model's output; it is invariant to the threshold.
    assert r_low["churn_probability"] == r_high["churn_probability"]


def test_predict_rejects_malformed_payload(client, sample_payload):
    bad = {**sample_payload, "Type": "Not-a-plan"}  # violates Literal
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_returns_503_without_model(monkeypatch, sample_payload, tmp_path):
    monkeypatch.setattr(settings, "models_dir", tmp_path)  # empty dir → no model
    serve.get_model.cache_clear()
    c = TestClient(serve.app, raise_server_exceptions=False)
    r = c.post("/predict", json=sample_payload)
    assert r.status_code == 503
    assert "model not found" in r.text.lower()
