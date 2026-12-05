"""
Suite complète de 22 tests automatisés Pytest pour l'API Intelligente Iris.
Couvre : accueil/santé/métadonnées/démo, prédiction simple & par lot,
validation Pydantic (422), authentification X-API-Key (401/503) et quota SlowAPI (429).
"""

import pytest
from fastapi.testclient import TestClient

from main import app, limiter

TEST_API_KEY = "test-iris-secret-key-2026"

SAMPLE_SETOSA = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}
SAMPLE_VERSICOLOR = {
    "sepal_length": 6.4,
    "sepal_width": 3.2,
    "petal_length": 4.5,
    "petal_width": 1.5,
}
SAMPLE_VIRGINICA = {
    "sepal_length": 6.3,
    "sepal_width": 3.3,
    "petal_length": 6.0,
    "petal_width": 2.5,
}


@pytest.fixture(autouse=True)
def setup_test_env(monkeypatch):
    """Configure une clé API de test et réinitialise le compteur SlowAPI avant chaque test."""
    monkeypatch.setenv("API_KEY", TEST_API_KEY)
    if hasattr(limiter, "_storage") and hasattr(limiter._storage, "reset"):
        limiter._storage.reset()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


# 1–4. Routes publiques : Accueil, Santé, Métadonnées, Interface /demo
def test_root_endpoint(client):
    resp = client.get("/")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "online"
    assert "version" in data


def test_health_endpoint_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["rate_limiter"] == "SlowAPI"


def test_model_info_metadata(client):
    resp = client.get("/model-info")
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_name"] == "RandomForestClassifier"
    assert data["evaluation"]["accuracy"] == pytest.approx(0.9, abs=0.01)
    assert data["classes"] == ["setosa", "versicolor", "virginica"]


def test_demo_interface_html(client):
    resp = client.get("/demo")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Iris AI Classifier" in resp.text


# 5–8. Prédictions simples pour les trois espèces & somme des probabilités
def test_predict_setosa_200(client):
    resp = client.post("/predict", json=SAMPLE_SETOSA, headers={"X-API-Key": TEST_API_KEY})
    assert resp.status_code == 200
    data = resp.json()
    assert data["prediction"] == "setosa"
    assert data["confidence"] == pytest.approx(1.0, abs=0.05)
    assert data["status"] == "success"


def test_predict_versicolor_200(client):
    resp = client.post("/predict", json=SAMPLE_VERSICOLOR, headers={"X-API-Key": TEST_API_KEY})
    assert resp.status_code == 200
    assert resp.json()["prediction"] == "versicolor"


def test_predict_virginica_200(client):
    resp = client.post("/predict", json=SAMPLE_VIRGINICA, headers={"X-API-Key": TEST_API_KEY})
    assert resp.status_code == 200
    assert resp.json()["prediction"] == "virginica"


def test_predict_probabilities_sum_to_1(client):
    resp = client.post("/predict", json=SAMPLE_SETOSA, headers={"X-API-Key": TEST_API_KEY})
    assert resp.status_code == 200
    probs = resp.json()["probabilities"]
    assert set(probs.keys()) == {"setosa", "versicolor", "virginica"}
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-3)


# 9–11. Prédiction par lot (POST /predict/batch)
def test_predict_batch_three_species_200(client):
    payload = {"flowers": [SAMPLE_SETOSA, SAMPLE_VERSICOLOR, SAMPLE_VIRGINICA]}
    resp = client.post("/predict/batch", json=payload, headers={"X-API-Key": TEST_API_KEY})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 3
    assert data["predictions"] == ["setosa", "versicolor", "virginica"]
    assert len(data["results"]) == 3


def test_predict_batch_empty_list_422(client):
    resp = client.post("/predict/batch", json={"flowers": []}, headers={"X-API-Key": TEST_API_KEY})
    assert resp.status_code == 422


def test_predict_batch_over_100_422(client):
    payload = {"flowers": [SAMPLE_SETOSA] * 101}
    resp = client.post("/predict/batch", json=payload, headers={"X-API-Key": TEST_API_KEY})
    assert resp.status_code == 422


# 12–16. Validation stricte Pydantic v2 (HTTP 422)
def test_validation_negative_sepal_422(client):
    bad = {**SAMPLE_SETOSA, "sepal_length": -5.0}
    resp = client.post("/predict", json=bad, headers={"X-API-Key": TEST_API_KEY})
    assert resp.status_code == 422
    assert resp.json()["detail"][0]["type"] == "greater_than"


def test_validation_missing_field_422(client):
    incomplete = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4}
    resp = client.post("/predict", json=incomplete, headers={"X-API-Key": TEST_API_KEY})
    assert resp.status_code == 422
    assert resp.json()["detail"][0]["type"] == "missing"


def test_validation_value_above_10_422(client):
    too_large = {**SAMPLE_SETOSA, "petal_length": 15.0}
    resp = client.post("/predict", json=too_large, headers={"X-API-Key": TEST_API_KEY})
    assert resp.status_code == 422


def test_validation_extra_field_422(client):
    extra = {**SAMPLE_SETOSA, "unknown_field": 1.2}
    resp = client.post("/predict", json=extra, headers={"X-API-Key": TEST_API_KEY})
    assert resp.status_code == 422
    assert resp.json()["detail"][0]["type"] == "extra_forbidden"


def test_validation_wrong_type_422(client):
    wrong_type = {**SAMPLE_SETOSA, "sepal_length": "cinq"}
    resp = client.post("/predict", json=wrong_type, headers={"X-API-Key": TEST_API_KEY})
    assert resp.status_code == 422


# 17–20. Sécurité par clé API (HTTP 401, 503, 200)
def test_auth_missing_api_key_401(client):
    resp = client.post("/predict", json=SAMPLE_SETOSA)
    assert resp.status_code == 401


def test_auth_invalid_api_key_401(client):
    resp = client.post("/predict", json=SAMPLE_SETOSA, headers={"X-API-Key": "cle-invalide"})
    assert resp.status_code == 401


def test_auth_server_key_missing_503(client, monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    resp = client.post("/predict", json=SAMPLE_SETOSA, headers={"X-API-Key": TEST_API_KEY})
    assert resp.status_code == 503


def test_predict_secure_valid_key_200(client):
    resp = client.post("/predict-secure", json=SAMPLE_VIRGINICA, headers={"X-API-Key": TEST_API_KEY})
    assert resp.status_code == 200
    data = resp.json()
    assert data["authenticated"] is True
    assert data["prediction"] == "virginica"


# 21–22. Limitation de débit SlowAPI (5 requêtes / minute)
def test_rate_limit_within_quota_200(client):
    for _ in range(5):
        resp = client.get("/limited")
        assert resp.status_code == 200


def test_rate_limit_exceeded_429(client):
    for _ in range(5):
        assert client.get("/limited").status_code == 200
    resp_6 = client.get("/limited")
    assert resp_6.status_code == 429
