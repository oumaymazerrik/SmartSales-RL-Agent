from deployment.salesforce.fictitious_profiles import PROFILE_FIELDS, profile
from deployment.salesforce import prepare_identity_update as updater
from deployment.salesforce.prepare_identity_update import prepare_updates, EXTERNAL_ID


def test_profile_is_deterministic_and_noncontactable():
    p = profile('SMARTSALES-DIV-LEAD-00001')
    assert p == profile('SMARTSALES-DIV-LEAD-00001')
    assert 'SIMULATION' not in p['LastName'] and 'simulation' not in p['Company'].lower()
    assert p['Email'].endswith('@example.invalid') and p['Website'].endswith('.example.invalid')
    assert 'HasOptedOutOfEmail' not in p and 'DoNotCall' not in p
    assert profile('SMARTSALES-DIV-LEAD-00001', include_optouts=True)['HasOptedOutOfEmail'] is True
    assert 'Phone' not in p


def test_identity_update_only_changes_profile_of_known_synthetic_records():
    record = {'Id': '00Q000000000001AAA', EXTERNAL_ID: 'SMARTSALES-DIV-LEAD-00001',
              'Description': 'SYNTHETIC TEST DATA ONLY | standard | cold | no real contact'}
    rows, skipped = prepare_updates([record, record,
        {**record, 'Id':'00Q000000000002AAA', 'Description':'Real contact'},
        {**record, 'Id':'00Q000000000003AAA', EXTERNAL_ID: 'UNKNOWN'}])
    assert len(rows) == 1 and skipped == 3
    assert set(rows[0]) == {'Id', *PROFILE_FIELDS}
    assert rows[0]['Id'] == record['Id']
    assert EXTERNAL_ID not in rows[0] and 'Description' not in rows[0]


def test_org_field_permissions_filter_missing_and_readonly_fields(monkeypatch):
    monkeypatch.setattr(updater, 'sf_json', lambda *args: {'updateable': True, 'fields': [
        {'name': field, 'updateable': True} for field in PROFILE_FIELDS
    ] + [{'name': 'DoNotCall', 'updateable': False}]})
    assert updater.writable_fields('SmartSalesDev') == PROFILE_FIELDS
