"""API and model bundle tests."""

import shutil

import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.inference.predict import BUNDLE_DIR, verify_bundle

PATIENT = {
    "age": 65, "sex": "male", "dzgroup": "COPD", "num_co": 2,
    "diabetes": True, "dementia": False,
    "meanbp": 80, "crea": 1.2, "alb": 3.0, "wblc": 10.5,
}


@pytest.fixture(scope="module")
def client():
    # The "with" block runs the start-up code that loads the model.
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_model_info(client):
    response = client.get("/model-info")

    assert response.status_code == 200
    assert "model_type" in response.json()


def test_predict_returns_a_valid_curve(client):
    body = client.post("/predict", json=PATIENT).json()

    assert [item["day"] for item in body["predictions"]] == [30, 90, 180]
    assert body["curve"]["days"][0] == 0
    assert body["curve"]["mean"][0] == 1.0
    assert len(body["curve"]["days"]) == len(body["curve"]["mean"]) == 181


def test_coma_patient_gets_a_warning(client):
    body = client.post("/predict", json={**PATIENT, "dzgroup": "Coma"}).json()

    assert any("Coma" in message for message in body["warnings"])


def test_missing_labs_are_accepted_and_reported(client):
    patient = {**PATIENT, "alb": None}

    body = client.post("/predict", json=patient).json()

    assert "alb is missing and was imputed." in body["warnings"]


@pytest.mark.parametrize(
    "change",
    [{"age": -5}, {"dzgroup": "Flu"}, {"unknown_field": 1}],
)
def test_invalid_input_is_rejected(client, change):
    response = client.post("/predict", json={**PATIENT, **change})

    assert response.status_code == 422


def test_modified_bundle_is_rejected(tmp_path):
    # Work on a copy so the real bundle is never touched.
    bundle = shutil.copytree(BUNDLE_DIR, tmp_path / "bundle")
    with open(bundle / "model_config.json", "a", encoding="utf-8") as file:
        file.write(" ")

    with pytest.raises(RuntimeError):
        verify_bundle(bundle)