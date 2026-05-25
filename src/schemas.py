"""Pydantic schemas for service requests and responses."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RealEstateInput(BaseModel):
    """Input object for real estate valuation."""

    model_config = ConfigDict(json_schema_extra={
        "example": {
            "city": "Moscow",
            "district": "West",
            "property_type": "apartment",
            "rooms": 2,
            "total_area": 54.0,
            "living_area": 34.0,
            "kitchen_area": 9.0,
            "floor": 7,
            "total_floors": 16,
            "building_year": 2014,
            "renovation": "euro",
            "has_balcony": True,
            "has_elevator": True,
            "distance_to_metro_min": 8.0,
            "distance_to_center_km": 9.5,
            "latitude": 55.75,
            "longitude": 37.55,
        }
    })

    city: str = Field(min_length=1)
    district: str = Field(min_length=1)
    property_type: str = Field(min_length=1)
    rooms: int = Field(ge=0)
    total_area: float = Field(gt=0)
    living_area: float = Field(gt=0)
    kitchen_area: float = Field(ge=0)
    floor: int = Field(ge=1)
    total_floors: int = Field(ge=1)
    building_year: int = Field(ge=1900, le=date.today().year)
    renovation: str = Field(min_length=1)
    has_balcony: bool
    has_elevator: bool
    distance_to_metro_min: float = Field(ge=0)
    distance_to_center_km: float = Field(ge=0)
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)

    @model_validator(mode="after")
    def validate_consistency(self) -> "RealEstateInput":
        """Validate cross-field consistency."""
        if self.floor > self.total_floors:
            raise ValueError("floor must be less than or equal to total_floors")
        if self.living_area > self.total_area:
            raise ValueError("living_area must be less than or equal to total_area")
        if self.kitchen_area > self.total_area:
            raise ValueError("kitchen_area must be less than or equal to total_area")
        return self


class PredictionResponse(BaseModel):
    """Prediction response returned by API and internal helper."""

    predicted_price: int
    predicted_price_per_sqm: int
    confidence_note: str
    model_version: str
