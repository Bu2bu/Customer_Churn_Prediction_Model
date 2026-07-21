"""FastAPI service: POST /predict, GET /health."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from sklearn.pipeline import Pipeline

from .config import settings
from .data import clean
from .features import prepare_for_prediction
from .schemas import CustomerFeatures, PredictionResponse

app = FastAPI(
    title="Customer Churn API",
    version="0.1.0",
    description="Score a telecom customer's churn probability from their contract + service features.",
)


@lru_cache(maxsize=1)
def get_model() -> Pipeline:
    """Load the persisted best model once per process."""
    path = Path(settings.models_dir) / "best_model.joblib"
    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail=(
                f"model not found at {path}. Train the model first: `churn train`, or set "
                "CHURN_MODELS_DIR to a directory containing best_model.joblib."
            ),
        )
    return joblib.load(path)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(
    features: CustomerFeatures,
    threshold: float = Query(0.5, ge=0.0, le=1.0, description="Decision threshold."),
) -> PredictionResponse:
    """Score a single customer."""
    model = get_model()
    df = pd.DataFrame([features.model_dump()]).set_index(settings.id_column)
    df = clean(df)
    x = prepare_for_prediction(df)
    proba = float(model.predict_proba(x)[0, 1])
    return PredictionResponse(
        customerID=features.customerID,
        churn_probability=proba,
        predicted_class=int(proba >= threshold),
        threshold=threshold,
    )
