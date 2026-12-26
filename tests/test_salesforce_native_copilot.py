"""Offline checks; the native Apex tests require a reachable Salesforce organization."""
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from deployment.salesforce.build_native_facts import build_facts, TARGET

SF = Path(__file__).resolve().parents[1] / 'deployment/salesforce'
DEFAULT = SF / 'force-app/main/default'
NS = {'m':'http://soap.sforce.com/2006/04/metadata'}


def test_native_facts_match_measured_reports():
    assert json.loads(TARGET.read_text(encoding='utf-8')) == build_facts()
    assert '52.7%' in build_facts()['independent']
    assert 'DDQN' in build_facts()['benchmark']


def test_native_templates_and_manifest_are_consistent():
    manifest = ET.parse(SF / 'manifest/copilot-package.xml')
    types = {t.findtext('m:name', namespaces=NS): {v.text for v in t.findall('m:members', NS)} for t in manifest.findall('m:types', NS)}
    assert {'SmartSalesNativeCopilot','SmartSalesAgentforceAction','SmartSalesCopilotTest'} <= types['ApexClass']
    assert 'SmartSalesMeasuredFacts' in types['StaticResource']
    assert 'SmartSales_External_LLM_Fallback' in types['CustomPermission']
    native = (DEFAULT / 'classes/SmartSalesNativeCopilot.cls').read_text(encoding='utf-8')
    assert 'ConnectApi.EinsteinLLM.generateMessagesForPromptTemplate' in native
    for name in ('SmartSales_Lead_Copilot','SmartSales_Dashboard_Copilot'):
        assert name in native and '{!$Input:Context}' in (SF/'prompts'/f'{name}.txt').read_text(encoding='utf-8')
    assert 'Input:Context' in native


def test_permission_is_explicit_and_snapshot_read_only_for_reviewer():
    controller = (DEFAULT/'classes/SmartSalesCopilotController.cls').read_text(encoding='utf-8')
    assert controller.index('SmartSalesNativeCopilot.lead') < controller.index('callApi(mode,context)')
    assert "FeatureManagement.checkPermission('SmartSales_External_LLM_Fallback')" in controller
    reviewer = ET.parse(DEFAULT/'permissionsets/SmartSales_Reviewer.permissionset-meta.xml')
    permissions = {f.findtext('m:field', namespaces=NS): f.findtext('m:editable', namespaces=NS) for f in reviewer.findall('m:fieldPermissions',NS)}
    assert permissions['Lead.SmartSales_Recommendation__c']=='false'
    assert permissions['Lead.SmartSales_Review_Status__c']=='true'
    main_set=(DEFAULT/'permissionsets/SmartSales_Copilot.permissionset-meta.xml').read_text(encoding='utf-8')
    assert 'SmartSales_External_LLM_Fallback' not in main_set
    assert '<editable>true</editable>' not in main_set and '<allowEdit>true</allowEdit>' not in main_set
