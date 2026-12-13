import pytest
from fastapi.testclient import TestClient
from deployment.api.main import app
from deployment.api.state_builder import CRMProspect, StateBuilder


VALID_CRM = {
    "lead_id": "LEAD-001",
    "emails_opened": 4,
    "emails_replied": 2,
    "calls_answered": 2,
    "interest_score": 80,
    "available_budget": 9000,
    "product_price": 10000,
    "readiness_score": 50,
    "contacts_last_7_days": 2,
    "days_since_last_contact": 2,
    "days_remaining": 20,
    "sales_cycle_days": 20
}

FEATURES = [
    "engagement",
    "interest",
    "budget",
    "readiness",
    "fatigue",
    "remaining_time"
]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def build(**changes):
    prospect = CRMProspect(**{**VALID_CRM, **changes})
    return StateBuilder.build(prospect)


def test_expected_state():
    state = build()

    assert state == pytest.approx({
        "engagement": 0.7066666667,
        "interest": 0.8,
        "budget": 0.9,
        "readiness": 0.5,
        "fatigue": 0.2040816327,
        "remaining_time": 1.0
    })


def test_feature_order():
    assert list(build()) == FEATURES


def test_normalized_range():
    assert all(0 <= value <= 1 for value in build().values())


@pytest.mark.parametrize(
    "budget,expected",
    [(0, 0), (1000, 0.1), (5000, 0.5),
     (10000, 1), (20000, 1)]
)
def test_budget_normalization(budget, expected):
    assert build(available_budget=budget)["budget"] == pytest.approx(expected)


def test_zero_engagement():
    state = build(
        emails_opened=0,
        emails_replied=0,
        calls_answered=0
    )

    assert state["engagement"] == 0


def test_maximum_engagement():
    state = build(
        emails_opened=100,
        emails_replied=100,
        calls_answered=100
    )

    assert state["engagement"] == pytest.approx(1)


def test_maximum_fatigue():
    state = build(
        contacts_last_7_days=7,
        days_since_last_contact=0
    )

    assert state["fatigue"] == 1


def test_fatigue_recovery():
    state = build(
        contacts_last_7_days=7,
        days_since_last_contact=7
    )

    assert state["fatigue"] == 0


def test_no_contacts():
    assert build(contacts_last_7_days=0)["fatigue"] == 0


def test_expired_sales_cycle():
    assert build(days_remaining=0)["remaining_time"] == 0


def test_remaining_time_clipping():
    assert build(days_remaining=50)["remaining_time"] == 1


def test_half_remaining_time():
    assert build(days_remaining=10)["remaining_time"] == 0.5


def test_state_builder_endpoint(client):
    response = client.post("/state/build", json=VALID_CRM)

    assert response.status_code == 200

    data = response.json()

    assert data["lead_id"] == "LEAD-001"
    assert data["state_builder_version"] == "1.0"
    assert data["normalized_state"] == pytest.approx(build())


def test_crm_prediction(client):
    response = client.post("/predict/crm", json=VALID_CRM)

    assert response.status_code == 200

    data = response.json()

    assert data["lead_id"] == "LEAD-001"
    assert data["recommendation"]["recommended_action"] == "Demo"
    assert data["recommendation"]["human_review_required"] is True


def test_prediction_equivalence(client):
    crm_response = client.post(
        "/predict/crm", json=VALID_CRM
    )

    assert crm_response.status_code == 200

    crm = crm_response.json()

    response = client.post(
        "/predict", json=crm["normalized_state"]
    )

    assert response.status_code == 200
    assert response.json() == crm["recommendation"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("product_price", 0),
        ("product_price", -100),
        ("available_budget", -10),
        ("interest_score", 101),
        ("interest_score", -1),
        ("readiness_score", 101),
        ("readiness_score", -1),
        ("emails_opened", -1),
        ("emails_replied", -1),
        ("calls_answered", -1),
        ("contacts_last_7_days", -1),
        ("days_since_last_contact", -1),
        ("days_remaining", -1),
        ("sales_cycle_days", 0),
        ("lead_id", "")
    ]
)
def test_invalid_crm_input(client, field, value):
    response = client.post(
        "/predict/crm",
        json={**VALID_CRM, field: value}
    )

    assert response.status_code == 422


@pytest.mark.parametrize("field", list(VALID_CRM))
def test_missing_crm_fields(client, field):
    data = VALID_CRM.copy()
    del data[field]

    response = client.post("/predict/crm", json=data)

    assert response.status_code == 422


def test_unknown_crm_field(client):
    response = client.post(
        "/predict/crm",
        json={**VALID_CRM, "unknown_field": 123}
    )

    assert response.status_code == 422


def test_empty_crm_request(client):
    assert client.post("/predict/crm", json={}).status_code == 422
