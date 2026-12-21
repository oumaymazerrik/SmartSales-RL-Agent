import json
from pathlib import Path
from xml.etree import ElementTree as ET

import pandas as pd

from deployment.salesforce.prepare_simulation_import import prepare, EXTERNAL_ID
from deployment.salesforce.adapter import to_crm_payload

HERE = Path(__file__).resolve().parents[1] / 'deployment' / 'salesforce'
NS = {'m': 'http://soap.sforce.com/2006/04/metadata'}


def test_import_is_stratified_valid_and_reproducible():
    data, summary = prepare()
    assert len(data) == data[EXTERNAL_ID].nunique() == 500
    assert len(summary) == 17
    assert sum(s['count'] for s in summary if s['dataset'] == 'standard') == 350
    assert sum(s['count'] for s in summary if s['dataset'] == 'special') == 150
    assert 'Phone' not in data and data['Email'].str.endswith('@example.invalid').all()
    assert data['Email'].is_unique
    assert 'HasOptedOutOfEmail' not in data and 'DoNotCall' not in data
    assert data['Description'].str.startswith('SYNTHETIC TEST DATA ONLY').all()
    mapping = json.loads((HERE / 'field_mapping.example.json').read_text())
    for row in data.to_dict('records'):
        to_crm_payload({**row, 'Id': row[EXTERNAL_ID]}, mapping)
    pd.testing.assert_frame_equal(data, prepare()[0])
    pd.testing.assert_frame_equal(data, pd.read_csv(HERE / 'data' / 'synthetic_leads_500.csv'), check_dtype=False)


def test_metadata_covers_all_input_fields():
    root = HERE / 'force-app' / 'main' / 'default'
    mapping = json.loads((HERE / 'field_mapping.example.json').read_text())
    required = set(mapping.values()) - {'Id'} | {EXTERNAL_ID}
    fields = {}
    for field in (root / 'objects' / 'Lead' / 'fields').glob('*.xml'):
        tree = ET.parse(field)
        fields[tree.findtext('m:fullName', namespaces=NS)] = tree
    assert required <= fields.keys()
    assert fields[EXTERNAL_ID].findtext('m:unique', namespaces=NS) == 'true'
    assert fields[EXTERNAL_ID].findtext('m:externalId', namespaces=NS) == 'true'
    permset = ET.parse(root / 'permissionsets' / 'SmartSales_Simulation.permissionset-meta.xml')
    assert {p.findtext('m:field', namespaces=NS) for p in permset.findall('m:fieldPermissions', NS)} == {'Lead.' + field for field in required}


def test_v2_full_cohort_does_not_overlap_pilot():
    data, summary = prepare('v2')
    pilot, _ = prepare()
    assert len(data) == data[EXTERNAL_ID].nunique() == 5500
    assert set(data[EXTERNAL_ID]).isdisjoint(pilot[EXTERNAL_ID])
    assert sum(s['count'] for s in summary if s['dataset'] == 'standard') == 5000
    assert sum(s['count'] for s in summary if s['dataset'] == 'special') == 500
    assert data[EXTERNAL_ID].str.startswith('SMARTSALES-DIV-').all()
    pd.testing.assert_frame_equal(data, pd.read_csv(HERE / 'data' / 'synthetic_leads_5500.csv'), check_dtype=False)


def test_v2_sample_covers_all_scenarios_without_pilot_overlap():
    data, summary = prepare('v2-sample')
    full, _ = prepare('v2')
    pilot, _ = prepare()
    assert len(data) == data[EXTERNAL_ID].nunique() == 1000
    assert len(summary) == 17
    assert sum(s['count'] for s in summary if s['dataset'] == 'standard') == 700
    assert sum(s['count'] for s in summary if s['dataset'] == 'special') == 300
    assert set(data[EXTERNAL_ID]) <= set(full[EXTERNAL_ID])
    assert set(data[EXTERNAL_ID]).isdisjoint(pilot[EXTERNAL_ID])
    pd.testing.assert_frame_equal(data, pd.read_csv(HERE / 'data' / 'synthetic_leads_1000.csv'), check_dtype=False)
