"""Model training and evaluation."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import FEATURE_COLUMNS, METRICS_PATH, MODEL_PATH, MODEL_VERSION, RANDOM_STATE, ensure_directories
from src.data_preprocessing import build_preprocessing_pipeline, clean_data, load_data, split_features_target


def _evaluate_model(y_true, y_pred) -> dict[str, float]:
    """Calculate regression metrics."""
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE": float(mean_absolute_percentage_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def _build_models() -> dict[str, object]:
    """Return candidate regressors for model selection."""
    return {
        "Ridge": Ridge(alpha=1.0),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=180,
            max_depth=18,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            n_estimators=260,
            learning_rate=0.055,
            max_depth=4,
            random_state=RANDOM_STATE,
            loss="squared_error",
        ),
    }


def train_and_save_model() -> dict:
    """Train candidate models, save the best full pipeline and metrics."""
    ensure_directories()
    df = clean_data(load_data())
    x, y = split_features_target(df)
    x = x[FEATURE_COLUMNS]

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=RANDOM_STATE)

    metrics_by_model: dict[str, dict[str, float]] = {}
    best_name = ""
    best_pipeline: Pipeline | None = None
    best_mape = float("inf")

    for name, estimator in _build_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessing_pipeline()),
                ("model", estimator),
            ]
        )
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        metrics = _evaluate_model(y_test, predictions)
        metrics_by_model[name] = metrics
        print(f"{name}: MAPE={metrics['MAPE']:.4f}, MAE={metrics['MAE']:.0f}, R2={metrics['R2']:.4f}")
        if metrics["MAPE"] < best_mape:
            best_mape = metrics["MAPE"]
            best_name = name
            best_pipeline = pipeline

    if best_pipeline is None:
        raise RuntimeError("No model was trained.")

    joblib.dump(best_pipeline, MODEL_PATH)
    result = {
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_rows": int(len(df)),
        "test_size": 0.2,
        "target_mape": 0.15,
        "best_model": best_name,
        "best_metrics": metrics_by_model[best_name],
        "all_metrics": metrics_by_model,
        "features": FEATURE_COLUMNS,
        "target_achieved": bool(metrics_by_model[best_name]["MAPE"] <= 0.15),
        "data_note": "Synthetic demonstration dataset; metrics do not represent production quality.",
    }
    METRICS_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Best model: {best_name}")
    print(f"Model saved to {MODEL_PATH}")
    print(f"Metrics saved to {METRICS_PATH}")
    if result["target_achieved"]:
        print("Целевой уровень точности достигнут: MAPE <= 15%")
    else:
        print("Целевой уровень точности не достигнут, требуется доработка признаков/модели")
    return result


def main() -> None:
    """CLI entrypoint for training."""
    train_and_save_model()


if __name__ == "__main__":
    main()
