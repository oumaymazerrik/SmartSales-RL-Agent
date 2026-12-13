
import math
import pytest

from fastapi.testclient import TestClient
from deployment.api.main import app


VALID_STATE = {
    "engagement": 0.7,
    "interest": 0.8,
    "budget": 0.9,
    "readiness": 0.5,
    "fatigue": 0.2,
    "remaining_time": 1.0
}

ACTIONS = ["Email", "Call", "Demo", "Wait", "Disqualify"]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True
    assert response.json()["model_integrity"] == "verified"


def test_model_information(client):
    response = client.get("/model/info")
    assert response.status_code == 200

    data = response.json()

    assert data["algorithm"] == "PPO-Clip"
    assert data["training_seed"] == 42
    assert data["state_dimension"] == 6
    assert data["action_dimension"] == 5
    assert data["inference_mode"] == "greedy"
    assert len(data["sha256"]) == 64


@pytest.mark.parametrize(
    "state,expected",
    [
        (VALID_STATE, "Demo"),
        (
            {
                **VALID_STATE,
                "fatigue": 0.95,
                "remaining_time": 0.7
            },
            "Wait"
        ),
        (
            {
                "engagement": 0.4,
                "interest": 0.3,
                "budget": 0.1,
                "readiness": 0.2,
                "fatigue": 0.1,
                "remaining_time": 1.0
            },
            "Disqualify"
        )
    ]
)
def test_commercial_scenarios(client, state, expected):
    response = client.post("/predict", json=state)

    assert response.status_code == 200

    data = response.json()

    assert data["recommended_action"] == expected
    assert data["human_review_required"] is True
    assert data["deployment_status"] == "prototype"


def test_probability_distribution(client):
    response = client.post("/predict", json=VALID_STATE)
    assert response.status_code == 200

    probabilities = response.json()["action_probabilities"]

    assert set(probabilities) == set(ACTIONS)

    assert all(
        math.isfinite(p) and 0 <= p <= 1
        for p in probabilities.values()
    )

    assert sum(probabilities.values()) == pytest.approx(
        1.0, abs=1e-6
    )


def test_greedy_action(client):
    data = client.post("/predict", json=VALID_STATE).json()

    probabilities = data["action_probabilities"]

    expected = max(ACTIONS, key=probabilities.get)

    assert data["recommended_action"] == expected
    assert data["action_id"] == ACTIONS.index(expected)
    assert data["selected_probability"] == pytest.approx(
        probabilities[expected]
    )


def test_critic_value(client):
    data = client.post("/predict", json=VALID_STATE).json()
    assert math.isfinite(data["estimated_state_value"])


def test_deterministic_prediction(client):
    predictions = [
        client.post("/predict", json=VALID_STATE).json()
        for _ in range(10)
    ]

    assert all(p == predictions[0] for p in predictions)


@pytest.mark.parametrize("feature", list(VALID_STATE))
@pytest.mark.parametrize("value", [-0.1, 1.1, "invalid", None])
def test_invalid_values(client, feature, value):
    state = {**VALID_STATE, feature: value}

    response = client.post("/predict", json=state)

    assert response.status_code == 422


@pytest.mark.parametrize("feature", list(VALID_STATE))
def test_missing_features(client, feature):
    state = VALID_STATE.copy()
    del state[feature]

    response = client.post("/predict", json=state)

    assert response.status_code == 422


def test_extra_feature(client):
    response = client.post(
        "/predict",
        json={**VALID_STATE, "unknown_feature": 0.5}
    )

    assert response.status_code == 422


def test_empty_request(client):
    assert client.post("/predict", json={}).status_code == 422


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_boundary_values(client, value):
    state = {feature: value for feature in VALID_STATE}

    response = client.post("/predict", json=state)

    assert response.status_code == 200
    assert response.json()["recommended_action"] in ACTIONS
    assert math.isfinite(response.json()["estimated_state_value"])


def test_unknown_endpoint(client):
    assert client.get("/unknown").status_code == 404


def test_invalid_http_method(client):
    assert client.get("/predict").status_code == 405
