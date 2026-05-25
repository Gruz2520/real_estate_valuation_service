"""Data loading, validation, cleaning and preprocessing pipeline."""

from __future__ import annotations

from datetime import date

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RAW_DATA_PATH, REQUIRED_COLUMNS, TARGET_COLUMN
from src.data_generation import ensure_dataset_exists


def load_data(path=RAW_DATA_PATH, create_if_missing: bool = True) -> pd.DataFrame:
    """Load a CSV dataset, optionally creating the demo dataset first."""
    if not path.exists():
        if not create_if_missing:
            raise FileNotFoundError(f"Dataset not found: {path}")
        ensure_dataset_exists()
    return pd.read_csv(path)


def validate_required_columns(df: pd.DataFrame) -> None:
    """Validate that all required project columns are present."""
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove impossible records and normalize basic column types."""
    validate_required_columns(df)
    cleaned = df.copy()

    boolean_columns = ["has_balcony", "has_elevator"]
    for column in boolean_columns:
        cleaned[column] = cleaned[column].astype("boolean")

    current_year = date.today().year
    mask = (
        (cleaned["total_area"] > 0)
        & (cleaned["price"] > 0)
        & (cleaned["rooms"] >= 0)
        & (cleaned["floor"] <= cleaned["total_floors"])
        & (cleaned["building_year"].between(1900, current_year))
    )
    cleaned = cleaned.loc[mask].drop_duplicates().reset_index(drop=True)
    return cleaned


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split dataframe into model features and target column."""
    validate_required_columns(df)
    return df.drop(columns=[TARGET_COLUMN]), df[TARGET_COLUMN]


def build_preprocessing_pipeline() -> ColumnTransformer:
    """Build a sklearn preprocessing pipeline for numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
