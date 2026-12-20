import math
import pytest
from fastapi.testclient import TestClient
from deployment.api.main import app
from experiments.optimization.sales_env_contextual import PROFILES
from deployment.api.contextual import STATE_FIELDS

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c

def test_versions_and_integrity(client):
    assert client.get("/model/info").json()["training_seed"]==42
    assert client.get("/v4/health").json()["model_integrity"]=="verified"
    meta=client.get("/v4/model/info").json()
    assert meta["training_seed"]==73 and meta["training_steps"]==100000
    assert meta["activation"]=="Tanh"

@pytest.mark.parametrize("name,action",[("cold","Email"),("qualification","Call"),("ready","Demo"),("fatigued","Wait"),("no_budget","Disqualify")])
def test_contextual_profiles(client,name,action):
    data=client.post("/v4/predict",json=dict(zip(STATE_FIELDS,PROFILES[name]))).json()
    assert data["model_recommended_action"]==action
    assert data["recommended_action"]==action
    probs=data["action_probabilities"]
    assert len(probs)==5 and sum(probs.values())==pytest.approx(1.,abs=1e-6)
    assert math.isfinite(data["estimated_state_value"])
    assert data["human_review_required"] is True and data["automatic_execution_allowed"] is False
    assert data["model_recommended_action"]==max(probs,key=probs.get)

CRM=dict(lead_id="TEST-CRM",emails_opened=5,emails_replied=3,calls_answered=3,
         interest_score=95,available_budget=35000,product_price=30000,readiness_score=90,
         contacts_last_7_days=1,days_since_last_contact=3,days_remaining=12,sales_cycle_days=30)

def test_crm_contract(client):
    response=client.post("/v4/predict/crm",json=CRM)
    assert response.status_code==200
    d=response.json()
    assert d["lead_id"]=="TEST-CRM" and d["normalized_state"]["budget"]==1.
    assert d["recommendation"]["model_recommended_action"]=="Demo"

def test_expired_no_forward(client):
    data=client.post("/v4/predict/crm",json={**CRM,"days_remaining":0}).json()["recommendation"]
    assert data["recommended_action"] is None and "expired_cycle" in data["review_flags"]
    assert data["model_recommended_action"] in data["action_probabilities"]

def test_invalid_input(client):
    assert client.post("/v4/predict",json={"engagement":2}).status_code==422
    assert client.post("/v4/predict/crm",json={**CRM,"product_price":0}).status_code==422

def test_api_equal_saved_crm_probabilities(client):
    import pandas as pd
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    df=pd.read_csv(root/"experiments/optimization/results/run_contextual_warm_20261220/context_warm_deep/73/crm_predictions.csv")
    for row in df.sample(20,random_state=7).to_dict("records"):
        data=client.post("/v4/predict",json={k:row[k] for k in STATE_FIELDS}).json()
        assert data["model_recommended_action"]==row["action"]
        for k,p in data["action_probabilities"].items():
            assert p==pytest.approx(row["p_"+k],abs=1e-6)

def test_salesforce_example_mapping(client):
    import json
    from pathlib import Path
    from deployment.salesforce.adapter import to_crm_payload
    root=Path(__file__).resolve().parents[1]/"deployment/salesforce"
    record=json.loads((root/"lead.example.json").read_text(encoding="utf-8-sig"))
    mapping=json.loads((root/"field_mapping.example.json").read_text(encoding="utf-8-sig"))
    payload=to_crm_payload(record,mapping)
    response=client.post("/v4/predict/crm",json=payload)
    assert response.status_code==200
    assert response.json()["recommendation"]["model_recommended_action"]=="Demo"
    with pytest.raises(ValueError,match="Missing mapped fields"):
        to_crm_payload({},mapping)
