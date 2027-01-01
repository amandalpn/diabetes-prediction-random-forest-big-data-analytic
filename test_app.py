from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_index_returns_html():
    res = client.get("/")
    assert res.status_code == 200
    assert "Diabetes Risk Dashboard" in res.text


def test_metrics_endpoint():
    res = client.get("/api/metrics")
    assert res.status_code == 200
    data = res.json()
    assert data["accuracy"] > 0.9
    assert len(data["top_features"]) > 0


def test_predict_low_and_high_risk():
    low_payload = {
        "gender": "Female",
        "age": 28,
        "hypertension": 0,
        "heart_disease": 0,
        "smoking_history": "non-smoker",
        "bmi": 22.0,
        "HbA1c_level": 5.2,
        "blood_glucose_level": 90,
    }
    res_low = client.post("/api/predict", json=low_payload)
    assert res_low.status_code == 200
    assert res_low.json()["risk_code"] == "low"
    assert res_low.json()["prediction"] == 0

    high_payload = {
        "gender": "Male",
        "age": 62,
        "hypertension": 1,
        "heart_disease": 1,
        "smoking_history": "current",
        "bmi": 33.5,
        "HbA1c_level": 7.5,
        "blood_glucose_level": 220,
    }
    res_high = client.post("/api/predict", json=high_payload)
    assert res_high.status_code == 200
    assert res_high.json()["risk_code"] == "high"
    assert res_high.json()["prediction"] == 1


def test_predict_rejects_invalid_bounds():
    bad_payload = {
        "gender": "Female",
        "age": -5,
        "hypertension": 0,
        "heart_disease": 0,
        "smoking_history": "non-smoker",
        "bmi": 22.0,
        "HbA1c_level": 5.2,
        "blood_glucose_level": 90,
    }
    res = client.post("/api/predict", json=bad_payload)
    assert res.status_code == 422
