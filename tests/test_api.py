"""Vérifie le contrat HTTP de l'API."""
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_valid_prediction():
    response = client.post("/predict", json={"nom": "MEDICAMENT", "dci1": "SUBSTANCE", "dosage1": 10, "unite_dosage1": "MG", "forme": "COMPRIME", "presentation": "BOITE", "ppv": 10, "ph": 8, "prix_br": 6, "taux_remboursement": 70})
    assert response.status_code == 200
    assert response.json()["type"] in {"P", "G"}

def test_invalid_request_returns_422():
    assert client.post("/predict", json={"unexpected": "value"}).status_code == 422
