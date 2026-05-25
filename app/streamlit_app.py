"""Streamlit user interface for preliminary property valuation."""

from __future__ import annotations

from datetime import date

import streamlit as st
from pydantic import ValidationError

from src.config import CITIES
from src.predict import predict_price
from src.schemas import RealEstateInput

st.set_page_config(page_title="Real Estate Valuation", layout="wide")

PROPERTY_TYPES = ["apartment", "studio", "house"]
RENOVATIONS = ["no_renovation", "cosmetic", "euro", "designer"]


def _factor_summary(data: dict) -> list[str]:
    """Build a concise explanation of major valuation factors."""
    factors = [
        f"Location: {data['city']}, district {data['district']}.",
        f"Area and layout: {data['total_area']} sqm, {data['rooms']} rooms.",
        f"Transport and center distance: {data['distance_to_metro_min']} min to metro, {data['distance_to_center_km']} km to center.",
        f"Building profile: year {data['building_year']}, floor {data['floor']} of {data['total_floors']}.",
        f"Condition: {data['renovation']}, balcony: {data['has_balcony']}, elevator: {data['has_elevator']}.",
    ]
    return factors


st.title("Оценка стоимости жилой недвижимости")

left, right = st.columns(2)

with left:
    city = st.selectbox("Город", list(CITIES.keys()))
    district = st.selectbox("Район", list(CITIES[city]["districts"].keys()))
    property_type = st.selectbox("Тип недвижимости", PROPERTY_TYPES)
    rooms = st.number_input("Количество комнат", min_value=0, max_value=8, value=2, step=1)
    total_area = st.number_input("Общая площадь, кв. м", min_value=10.0, max_value=300.0, value=54.0, step=1.0)
    living_area = st.number_input("Жилая площадь, кв. м", min_value=1.0, max_value=250.0, value=34.0, step=1.0)
    kitchen_area = st.number_input("Площадь кухни, кв. м", min_value=0.0, max_value=80.0, value=9.0, step=0.5)
    renovation = st.selectbox("Тип ремонта", RENOVATIONS, index=2)

with right:
    floor = st.number_input("Этаж", min_value=1, max_value=80, value=7, step=1)
    total_floors = st.number_input("Этажность дома", min_value=1, max_value=80, value=16, step=1)
    building_year = st.number_input("Год постройки", min_value=1900, max_value=date.today().year, value=2014, step=1)
    has_balcony = st.checkbox("Есть балкон", value=True)
    has_elevator = st.checkbox("Есть лифт", value=True)
    distance_to_metro_min = st.number_input("Расстояние до метро, мин", min_value=0.0, max_value=80.0, value=8.0, step=0.5)
    distance_to_center_km = st.number_input("Расстояние до центра, км", min_value=0.0, max_value=60.0, value=9.5, step=0.5)
    center_lat, center_lon = CITIES[city]["center"]
    latitude = st.number_input("Широта", min_value=-90.0, max_value=90.0, value=float(center_lat), format="%.6f")
    longitude = st.number_input("Долгота", min_value=-180.0, max_value=180.0, value=float(center_lon), format="%.6f")

if st.button("Оценить стоимость", type="primary"):
    input_data = {
        "city": city,
        "district": district,
        "property_type": property_type,
        "rooms": int(rooms),
        "total_area": float(total_area),
        "living_area": float(living_area),
        "kitchen_area": float(kitchen_area),
        "floor": int(floor),
        "total_floors": int(total_floors),
        "building_year": int(building_year),
        "renovation": renovation,
        "has_balcony": bool(has_balcony),
        "has_elevator": bool(has_elevator),
        "distance_to_metro_min": float(distance_to_metro_min),
        "distance_to_center_km": float(distance_to_center_km),
        "latitude": float(latitude),
        "longitude": float(longitude),
    }
    try:
        validated = RealEstateInput(**input_data)
        prediction = predict_price(validated.model_dump())
        st.metric("Прогнозная стоимость", f"{prediction['predicted_price']:,.0f} RUB".replace(",", " "))
        st.metric("Стоимость за кв. м", f"{prediction['predicted_price_per_sqm']:,.0f} RUB".replace(",", " "))
        st.warning("Оценка является модельной и не является официальной оценкой недвижимости.")
        st.subheader("Факторы, повлиявшие на оценку")
        for factor in _factor_summary(input_data):
            st.write(f"- {factor}")
    except ValidationError as exc:
        st.error(f"Проверьте параметры объекта: {exc}")
    except FileNotFoundError:
        st.error("Модель не найдена. Сначала выполните: python -m src.train_model")
    except ValueError as exc:
        st.error(str(exc))
