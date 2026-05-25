from fastapi.testclient import TestClient

from app.api import app

client = TestClient(app)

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


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_endpoint():
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_price"] > 0
    assert body["predicted_price_per_sqm"] > 0
