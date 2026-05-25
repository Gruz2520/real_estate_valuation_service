"""FastAPI application for real estate valuation."""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, HTTPException

from src.config import FEATURE_COLUMNS, METRICS_PATH, MODEL_VERSION
from src.predict import predict_price
from src.schemas import PredictionResponse, RealEstateInput

app = FastAPI(
    title="Real Estate Valuation Service",
    description="Educational MVP for automated residential property valuation.",
    version=MODEL_VERSION,
)


@app.get("/")
def root() -> dict[str, str]:
    """Return basic service information."""
    return {
        "service": "Real Estate Valuation Service",
        "description": "Automated preliminary residential property valuation MVP",
        "model_version": MODEL_VERSION,
    }


@app.get("/health")
def health() -> dict[str, str]:
    """Healthcheck endpoint."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: RealEstateInput) -> dict:
    """Predict property price from validated JSON payload."""
    try:
        return predict_price(payload.model_dump())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    """Return model metadata and training metrics when available."""
    metrics: dict[str, Any] = {}
    trained_at = None
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        trained_at = metrics.get("trained_at")

    return {
        "model_version": MODEL_VERSION,
        "trained_at": trained_at,
        "metrics": metrics.get("best_metrics", {}),
        "best_model": metrics.get("best_model"),
        "features": metrics.get("features", FEATURE_COLUMNS),
    }
