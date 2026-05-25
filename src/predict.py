"""Prediction helpers for saved real estate valuation model."""

from __future__ import annotations

import joblib
import pandas as pd

from src.config import FEATURE_COLUMNS, MODEL_PATH, MODEL_VERSION

CONFIDENCE_NOTE = "Оценка является модельной и предназначена для внутреннего предварительного анализа."


def load_model():
    """Load saved sklearn pipeline or raise a helpful error."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. Run `python -m src.train_model` first."
        )
    return joblib.load(MODEL_PATH)


def predict_price(input_data: dict) -> dict:
    """Predict real estate price from one input object."""
    missing = sorted(set(FEATURE_COLUMNS) - set(input_data.keys()))
    if missing:
        raise ValueError(f"Missing prediction fields: {', '.join(missing)}")

    total_area = float(input_data["total_area"])
    if total_area <= 0:
        raise ValueError("total_area must be positive")

    model = load_model()
    frame = pd.DataFrame([{column: input_data[column] for column in FEATURE_COLUMNS}])
    predicted_price = float(model.predict(frame)[0])
    predicted_price = max(predicted_price, 0.0)
    return {
        "predicted_price": int(round(predicted_price)),
        "predicted_price_per_sqm": int(round(predicted_price / total_area)),
        "confidence_note": CONFIDENCE_NOTE,
        "model_version": MODEL_VERSION,
    }
