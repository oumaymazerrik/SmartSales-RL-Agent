import json
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest
from fastapi.testclient import TestClient

from deployment.api.main import app
from deployment.salesforce import prepare_recommendations as exporter

HERE = Path(__file__).resolve().parents[1] / 'deployment' / 'salesforce'
NS = {'m': 'http://soap.sforce.com/2006/04/metadata'}


@pytest.fixture
def record():
    return {**json.loads((HERE / 'lead.example.json').read_text()),
            'Id': '00Q000000000001AAA', exporter.SIMULATION: 'SMARTSALES-DIV-TEST',
            exporter.SNAPSHOT: None, exporter.REVIEW: None}


def test_prepare_only_new_synthetic_leads_and_real_v4_response(record, monkeypatch):
    with TestClient(app) as client:
        def predict(payload):
            response = client.post('/v4/predict/crm', json=payload)
            assert response.status_code == 200
            return response.json()
        monkeypatch.setattr(exporter, 'request_recommendation', predict)
        records = [
            {**record, 'Id': '00Q000000000002AAA', exporter.SIMULATION: None},
            {**record, 'Id': '00Q000000000003AAA', exporter.SNAPSHOT: 'old'},
            {**record, 'Id': '00Q000000000004AAA', exporter.REVIEW: 'Approved'},
            record, record,
            {**record, 'Id': '00Q000000000005AAA', 'Product_Price__c': 0},
        ]
        rows, stats = exporter.prepare_rows(records, exporter.load_mapping(), 5)
        assert stats == {'prepared': 1, 'invalid': 1, 'skipped': 4}
        assert set(rows[0]) == {'Id', exporter.SNAPSHOT}
        snapshot = json.loads(rows[0][exporter.SNAPSHOT])
        assert snapshot['version'] == '4.0-contextual'
        assert len(snapshot['probabilities']) == 5 and len(snapshot['state']) == 6
        assert len(snapshot['inputs']) == 11 and snapshot['inputs']['Product_Price__c'] == record['Product_Price__c']
        assert snapshot['automatic_execution_allowed'] is False
        assert snapshot['human_review_required'] is True


def test_expired_lead_snapshot_is_blocked(record, monkeypatch):
    record['Days_Remaining__c'] = 0
    with TestClient(app) as client:
        monkeypatch.setattr(exporter, 'request_recommendation', lambda payload: client.post('/v4/predict/crm', json=payload).json())
        rows, _ = exporter.prepare_rows([record], exporter.load_mapping(), 1)
    snapshot = json.loads(rows[0][exporter.SNAPSHOT])
    assert snapshot['action'] is None and 'expired_cycle' in snapshot['flags']


def test_query_is_read_only_and_filters_reviewed_leads(monkeypatch):
    def cli(org, command):
        assert org == 'SmartSalesDev' and command[:3] == ['data', 'query', '--query']
        assert 'SmartSales_Simulation_Id__c != null' in command[3]
        assert 'SmartSales_Review_Status__c = null' in command[3]
        return {'records': [], 'totalSize': 0}
    monkeypatch.setattr(exporter, 'sf_json', cli)
    assert exporter.read_candidates('SmartSalesDev', exporter.load_mapping()) == []


def test_review_metadata_and_lwc_target():
    root = HERE / 'force-app' / 'main' / 'default'
    fields = root / 'objects' / 'Lead' / 'fields'
    assert ET.parse(fields / f'{exporter.SNAPSHOT}.field-meta.xml').findtext('m:type', namespaces=NS) == 'LongTextArea'
    review = ET.parse(fields / f'{exporter.REVIEW}.field-meta.xml')
    assert {v.text for v in review.findall('.//m:value/m:fullName', NS)} == {'Approved', 'Refused'}
    lwc = root / 'lwc' / 'smartSalesRecommendation'
    target = ET.parse(lwc / 'smartSalesRecommendation.js-meta.xml')
    assert target.findtext('m:targets/m:target', namespaces=NS) == 'lightning__RecordPage'
    assert target.findtext('.//m:objects/m:object', namespaces=NS) == 'Lead'
    assert 'updateRecord' in (lwc / 'smartSalesRecommendation.js').read_text(encoding='utf-8')
    assert 'automatic_execution_allowed' in (lwc / 'smartSalesRecommendation.js').read_text(encoding='utf-8')
