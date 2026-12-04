"""API REST FastAPI : exposition de la fonction predict()."""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model, predict

MODEL_PATH = os.environ.get("MODEL_PATH", "classifier.joblib")

model = None


@asynccontextmanager
async def lifespan(_app):
    """Charge le modèle depuis le disque au démarrage."""
    global model
    try:
        model = load_model(MODEL_PATH)
    except FileNotFoundError:
        print(f"Modèle introuvable : {MODEL_PATH} (lancez d'abord l'entraînement)")
    yield


app = FastAPI(title="Churn Prediction API", version="1.0", lifespan=lifespan)


class CustomerFeatures(BaseModel):
    """Caractéristiques d'un client (Gender : 0 = Female, 1 = Male)."""

    CreditScore: int = Field(..., examples=[650])
    Gender: int = Field(..., ge=0, le=1, examples=[1])
    Age: int = Field(..., ge=18, examples=[42])
    Tenure: int = Field(..., ge=0, examples=[3])
    Balance: float = Field(..., ge=0, examples=[60000.0])
    NumOfProducts: int = Field(..., ge=1, examples=[2])
    HasCrCard: int = Field(..., ge=0, le=1, examples=[1])
    IsActiveMember: int = Field(..., ge=0, le=1, examples=[0])
    EstimatedSalary: float = Field(..., ge=0, examples=[75000.0])


@app.get("/")
def root():
    """Route de santé."""
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict_route(features: CustomerFeatures):
    """Prédit si un client va quitter la banque (1) ou rester (0)."""
    if model is None:
        raise HTTPException(
            status_code=503, detail=f"Modèle non chargé ({MODEL_PATH})."
        )
    try:
        prediction = predict(model, features.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {exc}")
    return {"prediction": prediction}
