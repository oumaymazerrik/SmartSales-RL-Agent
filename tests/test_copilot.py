import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from deployment.api.main import app
from deployment.api import copilot


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv('SMARTSALES_COPILOT_TOKEN', 'test-token')
    with TestClient(app) as c:
        yield c


HEADERS = {'Authorization': 'Bearer test-token'}
CRM = dict(lead_id='test-lead', emails_opened=5, emails_replied=3, calls_answered=3,
           interest_score=95, available_budget=1000, product_price=1000, readiness_score=95,
           contacts_last_7_days=0, days_since_last_contact=7, days_remaining=25, sales_cycle_days=30)


class Fake:
    def complete(self, prompt, data, schema):
        if schema is copilot.Selection:
            return schema(fact_ids=['independent', 'benchmark'])
        assert 'lead_id' not in data['crm']
        assert 'not probability of conversion' in data['recommendation']['probability_semantics']
        fields = {k:'Draft for review.' for k in schema.model_fields if k not in ('analysis','limitations')}
        if 'content' in fields and 'analysis only' in prompt:
            fields['content'] = ''
        return schema(analysis='High interest; verify details.', limitations='Not a conversion forecast.', **fields)


def test_exact_ppo_result_and_auth(client, monkeypatch):
    monkeypatch.setattr(copilot, 'get_provider', Fake)
    assert client.post('/v4/copilot/analyze', json={'crm': CRM}).status_code == 401
    original = client.post('/v4/predict/crm', json=CRM).json()
    for endpoint in ('analyze', 'generate', 'chat'):
        result = client.post('/v4/copilot/'+endpoint, headers=HEADERS, json={'crm': CRM}).json()
        assert result['status'] == 'ok'
        assert result['prediction'] == original
    assert client.post('/v4/predict/crm', json=CRM).json() == original


def test_blocked_or_refused_never_calls_provider(client, monkeypatch):
    def fail():
        pytest.fail('Provider should not be invoked')
    monkeypatch.setattr(copilot, 'get_provider', fail)
    for payload in ({'crm': dict(CRM, days_remaining=0)}, {'crm': CRM, 'review_status':'Refused'}):
        result = client.post('/v4/copilot/generate', headers=HEADERS, json=payload).json()
        assert result['status'] == 'blocked' and result['draft'] is None


def test_failure_isolated_and_invalid_input(client, monkeypatch):
    def fail():
        raise copilot.ProviderUnavailable()
    monkeypatch.setattr(copilot, 'get_provider', fail)
    result = client.post('/v4/copilot/analyze', headers=HEADERS, json={'crm':CRM}).json()
    assert result['status'] == 'unavailable' and result['prediction']['recommendation']['automatic_execution_allowed'] is False
    assert client.post('/v4/copilot/generate', headers=HEADERS, json={'crm':CRM,'action':'Email'}).status_code == 422
    assert client.post('/v4/predict/crm', json=CRM).status_code == 200


def test_invalid_model_output(client, monkeypatch):
    class Bad:
        def complete(self, *_):
            return {'analysis':'fake', 'content':'outreach', 'limitations':'none', 'recommended_action':'Call'}
    monkeypatch.setattr(copilot, 'get_provider', Bad)
    assert client.post('/v4/copilot/analyze', headers=HEADERS, json={'crm':CRM}).json()['status'] == 'unavailable'


def test_dashboard_facts_only(client, monkeypatch):
    monkeypatch.setattr(copilot, 'get_provider', Fake)
    overview = dict(total=5,published=5,blocked=1,pending=3,stale=1,highFatigue=2,truncated=False,
                    actions=[{'action':a,'recommended':1} for a in copilot.TASKS],flags={},
                    ppoCycles={'total':5,'converted':2},ruleCycles={'total':5,'converted':1})
    result = client.post('/v4/copilot/dashboard-summary', headers=HEADERS, json={'overview':overview}).json()
    assert result['status'] == 'ok' and '52.7%' in result['facts'][0] and 'DDQN' in result['facts'][1]
    class Bad:
        def complete(self, *_):
            return copilot.Selection(fact_ids=['invented_99_percent'])
    monkeypatch.setattr(copilot, 'get_provider', Bad)
    result = client.post('/v4/copilot/dashboard-summary', headers=HEADERS, json={'overview':overview}).json()
    assert result['status'] == 'unavailable' and not any('invented' in f for f in result['facts'])


def test_remote_opt_in(monkeypatch):
    monkeypatch.setenv('SMARTSALES_LLM_PROVIDER','openai-compatible')
    monkeypatch.setenv('SMARTSALES_LLM_MODEL','test')
    monkeypatch.setenv('SMARTSALES_LLM_URL','https://example.com/v1')
    monkeypatch.setenv('SMARTSALES_LLM_API_KEY','fake')
    monkeypatch.delenv('SMARTSALES_ALLOW_REMOTE_LLM',raising=False)
    with pytest.raises(copilot.ProviderUnavailable):
        copilot.get_provider()


@pytest.mark.parametrize('action', list(copilot.ACTION_SCHEMAS))
def test_each_action_has_required_structured_sections(client, monkeypatch, action):
    prediction = client.post('/v4/predict/crm', json=CRM).json()
    prediction['recommendation'].update(model_recommended_action=action,recommended_action=action,review_flags=[])
    monkeypatch.setattr(copilot, 'predict_crm', lambda _: prediction)
    monkeypatch.setattr(copilot, 'get_provider', Fake)
    response = client.post('/v4/copilot/generate', headers=HEADERS, json={'crm':CRM}).json()
    assert response['status'] == 'ok'
    for key in copilot.ACTION_SCHEMAS[action].model_fields:
        if key in copilot.SECTION_LABELS:
            assert copilot.SECTION_LABELS[key] in response['draft']['content']
    if action == 'Disqualify':
        assert 'Human validation required' in response['draft']['content']
