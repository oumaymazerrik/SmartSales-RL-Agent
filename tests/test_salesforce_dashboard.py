from pathlib import Path
import json
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1] / 'deployment' / 'salesforce'
NS = {'m': 'http://soap.sforce.com/2006/04/metadata'}


def test_dashboard_manifest_and_app_page():
    manifest = ET.parse(ROOT / 'manifest' / 'dashboard-package.xml')
    types = {t.findtext('m:name', namespaces=NS): {v.text for v in t.findall('m:members', NS)}
             for t in manifest.findall('m:types', NS)}
    assert types == {'ApexClass': {'SmartSalesDashboardController', 'SmartSalesDashboardTest'},
                     'PermissionSet': {'SmartSales_Dashboard'},
                     'LightningComponentBundle': {'smartSalesDashboard'}}
    bundle = ROOT / 'force-app/main/default/lwc/smartSalesDashboard'
    meta = ET.parse(bundle / 'smartSalesDashboard.js-meta.xml')
    assert 'lightning__AppPage' in {t.text for t in meta.findall('m:targets/m:target', NS)}
    controller = ROOT / 'force-app/main/default/classes/SmartSalesDashboardController.cls'
    content = controller.read_text(encoding='utf-8')
    assert 'public with sharing class' in content and 'WITH USER_MODE' in content
    assert '@AuraEnabled(cacheable=true)' in content
    assert all(action in content for action in ('Email', 'Call', 'Demo', 'Wait', 'Disqualify'))
    # Apex identifiers are case-insensitive: avoid shadowing actions/inputs.
    assert 'for(String name : SmartSalesDashboardController.PPO_ACTION_NAMES)' in content
    assert 'for(String field : CRM_INPUT_FIELD_NAMES)' in content


def test_dashboard_separates_recommendations_and_execution():
    bundle = ROOT / 'force-app/main/default/lwc/smartSalesDashboard'
    markup = (bundle / 'smartSalesDashboard.html').read_text(encoding='utf-8')
    assert 'Les approbations sont des décisions, pas des actions exécutées.' in markup
    assert 'Aucune exécution automatique' in markup
    assert 'ne sont pas suivis' in markup
    for field in ('recommended', 'pending', 'approved', 'refused', 'blocked', 'stale'):
        assert '{row.' + field + '}' in markup


def test_published_benchmark_matches_measured_report():
    module = ROOT / 'force-app/main/default/lwc/smartSalesDashboard/benchmarkData.js'
    text = module.read_text(encoding='utf-8')
    data = json.loads(text.split('export const BENCHMARK = ',1)[1].strip().rstrip(';'))
    report = json.loads((ROOT.parents[1] / 'experiments/optimization/results/comparison_v4_30000/comparison.json').read_text())
    assert data['comparison'] == report['comparison']
    assert data['prospects'] == 1500 and len(data['comparison']) == 4
    assert all(r['seed_count']==3 for r in data['comparison'])
