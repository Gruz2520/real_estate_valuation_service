from src.predict import predict_price


VALID_PAYLOAD = {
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


def test_predict_price_returns_price():
    result = predict_price(VALID_PAYLOAD)
    assert "predicted_price" in result


def test_predict_price_is_positive():
    result = predict_price(VALID_PAYLOAD)
    assert result["predicted_price"] > 0
