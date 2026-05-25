"""Synthetic real estate dataset generation."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from src.config import CITIES, RAW_DATA_PATH, RANDOM_STATE, ensure_directories

PROPERTY_TYPE_MULTIPLIER = {
    "apartment": 1.00,
    "studio": 1.08,
    "house": 0.82,
}

RENOVATION_MULTIPLIER = {
    "no_renovation": 0.88,
    "cosmetic": 1.00,
    "euro": 1.12,
    "designer": 1.24,
}


def _choose_area(property_type: str, rooms: int, rng: np.random.Generator) -> tuple[float, float, float]:
    """Generate internally consistent area fields."""
    if property_type == "studio":
        total_area = rng.normal(31, 6)
    elif property_type == "house":
        total_area = rng.normal(95 + rooms * 22, 24)
    else:
        total_area = rng.normal(28 + rooms * 18, 10)

    total_area = float(np.clip(total_area, 18, 230))
    living_share = rng.uniform(0.50, 0.72) if property_type != "studio" else rng.uniform(0.62, 0.82)
    kitchen_share = rng.uniform(0.09, 0.18) if property_type != "studio" else rng.uniform(0.04, 0.10)
    living_area = float(np.clip(total_area * living_share, 12, total_area * 0.88))
    kitchen_area = float(np.clip(total_area * kitchen_share, 2, total_area * 0.25))
    return round(total_area, 1), round(living_area, 1), round(kitchen_area, 1)


def _calculate_price(row: dict, district_multiplier: float, base_price_per_sqm: int, rng: np.random.Generator) -> int:
    """Calculate price from explainable market-like factors plus moderate noise."""
    current_year = date.today().year
    age = max(current_year - row["building_year"], 0)
    age_factor = np.clip(1.16 - age * 0.003, 0.72, 1.18)
    center_factor = np.clip(1.20 - row["distance_to_center_km"] * 0.018, 0.72, 1.22)
    metro_factor = np.clip(1.12 - row["distance_to_metro_min"] * 0.006, 0.82, 1.12)
    floor_factor = 0.96 if row["floor"] == 1 else 1.02
    if row["floor"] == row["total_floors"]:
        floor_factor -= 0.03
    elevator_factor = 1.025 if row["has_elevator"] else 0.97
    balcony_factor = 1.018 if row["has_balcony"] else 0.99
    rooms_factor = 1.02 if row["rooms"] in {2, 3} else 0.98

    price = (
        row["total_area"]
        * base_price_per_sqm
        * district_multiplier
        * PROPERTY_TYPE_MULTIPLIER[row["property_type"]]
        * RENOVATION_MULTIPLIER[row["renovation"]]
        * age_factor
        * center_factor
        * metro_factor
        * floor_factor
        * elevator_factor
        * balcony_factor
        * rooms_factor
    )
    noise = rng.normal(1.0, 0.045)
    return int(max(price * noise, 1_000_000) // 10_000 * 10_000)


def generate_synthetic_dataset(n_samples: int = 5000, output_path=RAW_DATA_PATH, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate and save a synthetic real estate dataset."""
    ensure_directories()
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    city_names = list(CITIES.keys())
    city_probabilities = np.array([0.34, 0.23, 0.15, 0.14, 0.14])

    for _ in range(n_samples):
        city = rng.choice(city_names, p=city_probabilities)
        city_cfg = CITIES[city]
        district = rng.choice(list(city_cfg["districts"].keys()))
        district_multiplier = city_cfg["districts"][district]
        property_type = rng.choice(["apartment", "studio", "house"], p=[0.72, 0.18, 0.10])

        if property_type == "studio":
            rooms = 0
        elif property_type == "house":
            rooms = int(rng.choice([2, 3, 4, 5, 6], p=[0.12, 0.24, 0.30, 0.22, 0.12]))
        else:
            rooms = int(rng.choice([1, 2, 3, 4, 5], p=[0.28, 0.34, 0.24, 0.11, 0.03]))

        total_area, living_area, kitchen_area = _choose_area(property_type, rooms, rng)
        total_floors = int(rng.integers(3, 31)) if property_type != "house" else int(rng.integers(1, 4))
        floor = int(rng.integers(1, total_floors + 1))
        building_year = int(rng.choice(np.arange(1955, date.today().year + 1), p=None))
        renovation = rng.choice(["no_renovation", "cosmetic", "euro", "designer"], p=[0.18, 0.43, 0.29, 0.10])
        has_balcony = bool(rng.choice([True, False], p=[0.68, 0.32]))
        has_elevator = bool(total_floors >= 6 and rng.choice([True, False], p=[0.94, 0.06]))
        distance_to_center_km = float(np.clip(rng.gamma(shape=2.2, scale=3.8), 0.4, 28.0))
        distance_to_metro_min = float(np.clip(rng.gamma(shape=2.0, scale=4.2), 1.0, 38.0))
        lat_center, lon_center = city_cfg["center"]
        latitude = float(lat_center + rng.normal(0, 0.04) + distance_to_center_km / 600)
        longitude = float(lon_center + rng.normal(0, 0.05) + distance_to_center_km / 500)

        row = {
            "city": city,
            "district": district,
            "property_type": property_type,
            "rooms": rooms,
            "total_area": total_area,
            "living_area": living_area,
            "kitchen_area": kitchen_area,
            "floor": floor,
            "total_floors": total_floors,
            "building_year": building_year,
            "renovation": renovation,
            "has_balcony": has_balcony,
            "has_elevator": has_elevator,
            "distance_to_metro_min": round(distance_to_metro_min, 1),
            "distance_to_center_km": round(distance_to_center_km, 1),
            "latitude": round(latitude, 6),
            "longitude": round(longitude, 6),
        }
        row["price"] = _calculate_price(row, district_multiplier, city_cfg["price_per_sqm"], rng)
        rows.append(row)

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def ensure_dataset_exists(min_samples: int = 5000) -> pd.DataFrame:
    """Load the dataset or generate it when the CSV file is missing or too small."""
    if RAW_DATA_PATH.exists():
        df = pd.read_csv(RAW_DATA_PATH)
        if len(df) >= min_samples:
            return df
    return generate_synthetic_dataset(n_samples=min_samples)


def main() -> None:
    """CLI entrypoint for dataset generation."""
    df = ensure_dataset_exists()
    print(f"Dataset ready: {RAW_DATA_PATH}")
    print(f"Rows: {len(df)}, columns: {len(df.columns)}")


if __name__ == "__main__":
    main()
