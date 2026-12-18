"""Schema validation for POST /predict (and the other prediction endpoints)."""
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import make_state

EMAIL = "Hi team, the budget review moves to Thursday at 3pm in room 4B. Please bring the Q3 numbers."


def test_predict_valid_response_shape(client):
    c, _ = client
    r = c.post("/predict", json={"text": EMAIL})
    assert r.status_code == 200
    body = r.json()
    assert set(body) >= {"fine_tuned", "zero_shot", "request_hash", "logged", "prediction_id", "warnings"}
    assert isinstance(body["fine_tuned"]["summary"], str) and body["fine_tuned"]["summary"]
    assert body["fine_tuned"]["experiment_id"] == 1
    assert body["fine_tuned"]["latency_ms"] >= 0
    assert body["zero_shot"] is None
    assert len(body["request_hash"]) == 64


def test_predict_with_baseline_returns_both(client):
    c, _ = client
    body = c.post("/predict", json={"text": EMAIL, "include_baseline": True}).json()
    assert body["zero_shot"]["experiment_id"] == 2
    assert body["fine_tuned"]["summary"] != body["zero_shot"]["summary"]


@pytest.mark.parametrize("payload", [
    {},                                   # missing text
    {"text": ""},                         # empty
    {"text": "   \n\t "},                 # blank
    {"text": 123},                        # wrong type
    {"text": "x" * 4001},                 # over the length cap
    {"text": EMAIL, "surprise": 1},       # unknown field
    {"text": EMAIL, "client": "Bad Tag!"},
    {"text": EMAIL, "include_baseline": "maybe"},
])
def test_predict_rejects_bad_input(client, payload):
    c, _ = client
    assert c.post("/predict", json=payload).status_code == 422


def test_zero_shot_and_batch_schemas(client):
    c, _ = client
    assert c.post("/predict_zero_shot", json={"text": EMAIL}).status_code == 200
    assert c.post("/predict_batch", json={"texts": []}).status_code == 422
    assert c.post("/predict_batch", json={"texts": [EMAIL] * 26}).status_code == 422
    r = c.post("/predict_batch", json={"texts": [EMAIL, EMAIL + " Thanks."]})
    assert r.status_code == 200 and r.json()["n"] == 2


def test_cold_start_returns_503_not_a_fake_prediction(fake_db):
    c = TestClient(create_app(make_state(fake_db, ready=False)))
    r = c.post("/predict", json={"text": EMAIL})
    assert r.status_code == 503
    assert r.json()["detail"]["error"] == "models_loading"
    assert r.headers.get("retry-after") == "30"
    assert c.get("/healthz").json()["status"] == "loading"
    assert fake_db.rows["predictions"] == []


def test_out_of_distribution_warning(client):
    c, _ = client
    w = c.post("/predict", json={"text": "Привет, встреча завтра в десять утра в офисе"}).json()["warnings"]
    assert any(x.startswith("non_english_text") for x in w)
