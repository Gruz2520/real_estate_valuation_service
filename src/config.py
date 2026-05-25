"""Project configuration and shared paths."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_DATA_PATH = RAW_DATA_DIR / "real_estate_sample.csv"
MODEL_PATH = MODELS_DIR / "real_estate_model.joblib"
METRICS_PATH = REPORTS_DIR / "model_metrics.json"
EDA_REPORT_PATH = REPORTS_DIR / "eda_summary.md"

MODEL_VERSION = "v1.0"
RANDOM_STATE = 42
TARGET_COLUMN = "price"

NUMERIC_FEATURES = [
    "rooms",
    "total_area",
    "living_area",
    "kitchen_area",
    "floor",
    "total_floors",
    "building_year",
    "distance_to_metro_min",
    "distance_to_center_km",
    "latitude",
    "longitude",
]

CATEGORICAL_FEATURES = [
    "city",
    "district",
    "property_type",
    "renovation",
    "has_balcony",
    "has_elevator",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REQUIRED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]

CITIES = {
    "Moscow": {
        "center": (55.7558, 37.6173),
        "price_per_sqm": 330_000,
        "districts": {
            "Central": 1.45,
            "North": 1.12,
            "South": 0.95,
            "East": 0.92,
            "West": 1.20,
            "New Moscow": 0.78,
        },
    },
    "Saint Petersburg": {
        "center": (59.9343, 30.3351),
        "price_per_sqm": 220_000,
        "districts": {
            "Admiralteysky": 1.32,
            "Vasileostrovsky": 1.23,
            "Primorsky": 1.03,
            "Nevsky": 0.92,
            "Moskovsky": 1.12,
            "Kalininsky": 0.96,
        },
    },
    "Kazan": {
        "center": (55.7961, 49.1064),
        "price_per_sqm": 145_000,
        "districts": {
            "Vakhitovsky": 1.28,
            "Sovetsky": 1.00,
            "Privolzhsky": 0.92,
            "Novo-Savinovsky": 1.08,
            "Kirovsky": 0.86,
        },
    },
    "Yekaterinburg": {
        "center": (56.8389, 60.6057),
        "price_per_sqm": 130_000,
        "districts": {
            "Center": 1.22,
            "VIZ": 1.04,
            "Uralmash": 0.84,
            "Botanika": 1.02,
            "Akademichesky": 0.94,
        },
    },
    "Novosibirsk": {
        "center": (55.0302, 82.9204),
        "price_per_sqm": 118_000,
        "districts": {
            "Central": 1.20,
            "Zaeltsovsky": 1.06,
            "Oktyabrsky": 0.94,
            "Leninsky": 0.86,
            "Sovetsky": 0.98,
        },
    },
}


def ensure_directories() -> None:
    """Create all project output directories if they do not exist."""
    for path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, REPORTS_DIR, MODELS_DIR]:
        path.mkdir(parents=True, exist_ok=True)
