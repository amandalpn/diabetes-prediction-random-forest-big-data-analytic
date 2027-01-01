"""FastAPI web application for Diabetes Risk Prediction."""
import json
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Diabetes Risk Clinical Screener", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_pipeline = None
_metrics = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = joblib.load(ARTIFACTS_DIR / "model_pipeline.joblib")
    return _pipeline


def get_metrics():
    global _metrics
    if _metrics is None:
        _metrics = json.loads((ARTIFACTS_DIR / "model_metrics.json").read_text())
    return _metrics


class PredictionInput(BaseModel):
    gender: Literal["Female", "Male"]
    age: float = Field(..., ge=0, le=120)
    hypertension: int = Field(..., ge=0, le=1)
    heart_disease: int = Field(..., ge=0, le=1)
    smoking_history: Literal["non-smoker", "past_smoker", "current"]
    bmi: float = Field(..., ge=10.0, le=90.0)
    HbA1c_level: float = Field(..., ge=3.0, le=15.0)
    blood_glucose_level: float = Field(..., ge=40.0, le=500.0)


def _interpret_factors(payload: PredictionInput) -> list[dict]:
    factors = []

    if payload.HbA1c_level >= 6.5:
        factors.append({"name": "HbA1c Level", "value": f"{payload.HbA1c_level:.1f}%", "status": "high", "note": "Above 6.5% clinical threshold (strongest model predictor)."})
    elif payload.HbA1c_level >= 5.7:
        factors.append({"name": "HbA1c Level", "value": f"{payload.HbA1c_level:.1f}%", "status": "moderate", "note": "Within 5.7% to 6.4% pre-diabetic range."})
    else:
        factors.append({"name": "HbA1c Level", "value": f"{payload.HbA1c_level:.1f}%", "status": "normal", "note": "Within normal glycemic range (< 5.7%)."})

    if payload.blood_glucose_level >= 140:
        factors.append({"name": "Blood Glucose", "value": f"{int(payload.blood_glucose_level)} mg/dL", "status": "high", "note": "Elevated glucose level (>= 140 mg/dL)."})
    else:
        factors.append({"name": "Blood Glucose", "value": f"{int(payload.blood_glucose_level)} mg/dL", "status": "normal", "note": "Within typical baseline range (< 140 mg/dL)."})

    if payload.bmi >= 30:
        factors.append({"name": "BMI", "value": f"{payload.bmi:.1f}", "status": "high", "note": "Obesity range (>= 30.0), increases metabolic risk."})
    elif payload.bmi >= 25:
        factors.append({"name": "BMI", "value": f"{payload.bmi:.1f}", "status": "moderate", "note": "Overweight range (25.0 to 29.9)."})
    else:
        factors.append({"name": "BMI", "value": f"{payload.bmi:.1f}", "status": "normal", "note": "Healthy or lean range (< 25.0)."})

    if payload.age >= 45 or payload.hypertension == 1 or payload.heart_disease == 1:
        notes = []
        if payload.age >= 45:
            notes.append(f"age {int(payload.age)}")
        if payload.hypertension == 1:
            notes.append("hypertension")
        if payload.heart_disease == 1:
            notes.append("heart disease")
        factors.append({"name": "Clinical History", "value": ", ".join(notes), "status": "moderate", "note": "Additional demographic or cardiovascular risk factors present."})
    else:
        factors.append({"name": "Clinical History", "value": "No comorbidities", "status": "normal", "note": "No hypertension or heart disease reported."})

    return factors


@app.get("/")
def read_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/metrics")
def read_metrics():
    return get_metrics()


@app.post("/api/predict")
def predict_diabetes(payload: PredictionInput):
    pipeline = get_pipeline()
    input_df = pd.DataFrame([payload.model_dump()])
    proba = float(pipeline.predict_proba(input_df)[0][1])
    pred = int(proba >= 0.5)

    if proba >= 0.6:
        risk_level = "Elevated Risk"
        risk_code = "high"
        summary = "The model estimates an elevated likelihood of diabetes based on the submitted clinical markers. Clinical follow-up is recommended."
    elif proba >= 0.3:
        risk_level = "Moderate Risk"
        risk_code = "moderate"
        summary = "The model indicates borderline risk signals. Monitoring HbA1c, blood glucose, and lifestyle factors is advisable."
    else:
        risk_level = "Low Risk"
        risk_code = "low"
        summary = "The model estimates a low likelihood of diabetes given the current clinical profile."

    return {
        "prediction": pred,
        "probability": round(proba, 4),
        "probability_percent": round(proba * 100, 1),
        "risk_level": risk_level,
        "risk_code": risk_code,
        "summary": summary,
        "factors": _interpret_factors(payload),
    }
