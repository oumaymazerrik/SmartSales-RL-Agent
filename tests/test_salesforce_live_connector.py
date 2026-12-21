import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from deployment.salesforce import live_connector as connector


HERE = Path(__file__).resolve().parents[1] / 'deployment' / 'salesforce'
MAPPING = json.loads((HERE / 'field_mapping.example.json').read_text(encoding='utf-8-sig'))
RECORD = json.loads((HERE / 'lead.example.json').read_text(encoding='utf-8-sig'))


def test_query_reads_only_required_fields(monkeypatch):
    calls = []
    def cli(org, args):
        calls.append((org, args))
        return {'records': [RECORD]}
    monkeypatch.setattr(connector, 'sf_json', cli)
    assert connector.read_leads('SmartSalesDev', MAPPING) == [RECORD]
    assert calls == [('SmartSalesDev', ['data', 'query', '--query',
                       'SELECT ' + ', '.join(MAPPING.values()) + ' FROM Lead LIMIT 5'])]


def test_field_check_missing(monkeypatch):
    monkeypatch.setattr(connector, 'sf_json', lambda *args: {
        'queryable': True, 'fields': [{'name': 'Id'}]})
    assert connector.check_fields('SmartSalesDev', MAPPING) == list(MAPPING.values())[1:]


def test_field_check_complete(monkeypatch):
    monkeypatch.setattr(connector, 'sf_json', lambda *args: {
        'queryable': True, 'fields': [{'name': name} for name in MAPPING.values()]})
    assert connector.check_fields('SmartSalesDev', MAPPING) == []


@pytest.mark.parametrize('change', [{'limit': 0}, {'limit': 101}, {'lead_id': "a' OR Id != '"}])
def test_query_rejects_invalid_input(change):
    with pytest.raises(connector.ConnectorError):
        connector.build_query(MAPPING, **change)


def test_mapping_rejects_invalid_field():
    with pytest.raises(connector.ConnectorError):
        connector.build_query({**MAPPING, 'interest_score': 'Name FROM Contact'})


def test_valid_id_filter():
    assert connector.build_query(MAPPING, 1, '00Q000000000001AAA').endswith(
        "WHERE Id = '00Q000000000001AAA' LIMIT 1")


def test_simulation_only_query():
    assert connector.build_query(MAPPING, 5, simulation_only=True).endswith(
        'WHERE SmartSales_Simulation_Id__c != null LIMIT 5')


def test_simulation_bulk_limit():
    assert connector.build_query(MAPPING, 1500, simulation_only=True).endswith('LIMIT 1500')
    with pytest.raises(connector.ConnectorError):
        connector.build_query(MAPPING, 2001, simulation_only=True)


def test_summary_counts_unapproved_and_invalid():
    action = {'model_recommended_action': 'Demo', 'recommended_action': 'Demo', 'review_flags': []}
    blocked = {'model_recommended_action': 'Wait', 'recommended_action': None, 'review_flags': ['expired_cycle']}
    summary = connector.summarize([
        {'status': 'recommendation_received', 'recommendation': action},
        {'status': 'recommendation_received', 'recommendation': blocked},
        {'status': 'invalid_or_missing_crm_inputs'},
    ])
    assert summary['records_read'] == 3 and summary['predictions_received'] == 2
    assert summary['raw_ppo_actions'] == {'Email': 0, 'Call': 0, 'Demo': 1, 'Wait': 1, 'Disqualify': 0}
    assert summary['actions_pending_human_approval']['Wait'] == 0
    assert summary['review_only'] == summary['invalid_crm_inputs'] == 1


def test_cli_command_explicit_target_and_json(monkeypatch):
    monkeypatch.setattr(connector.shutil, 'which', lambda _: 'sf.cmd')
    def run(command, **kwargs):
        assert command == ['sf.cmd', 'sobject', 'describe', '--sobject', 'Lead',
                           '--target-org', 'SmartSalesDev', '--json']
        assert kwargs['capture_output'] is True
        return SimpleNamespace(returncode=0, stdout='{"status":0,"result":{"queryable":true}}')
    monkeypatch.setattr(connector.subprocess, 'run', run)
    assert connector.sf_json('SmartSalesDev', ['sobject', 'describe', '--sobject', 'Lead']) == {'queryable': True}


def test_invalid_org_rejected():
    with pytest.raises(connector.ConnectorError):
        connector.sf_json('alias & other', [])


def test_recommendation_and_no_imputation(monkeypatch):
    from fastapi.testclient import TestClient
    from deployment.api.main import app
    with TestClient(app) as client:
        def predict(payload):
            response = client.post('/v4/predict/crm', json=payload)
            assert response.status_code == 200
            return response.json()
        monkeypatch.setattr(connector, 'request_recommendation', predict)
        results = connector.recommend([RECORD, {**RECORD, 'Product_Price__c': None}], MAPPING)
        assert results[0]['recommendation']['model_recommended_action'] == 'Demo'
        assert results[0]['recommendation']['automatic_execution_allowed'] is False
        assert results[1]['status'] == 'invalid_or_missing_crm_inputs'
