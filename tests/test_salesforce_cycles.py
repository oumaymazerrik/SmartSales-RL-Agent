import io
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from deployment.salesforce import simulate_sales_cycles as cycles
from experiments.optimization.sales_env_contextual import SalesEnvContextual


def test_simulated_reactions_and_state_transition():
    state=np.array([.5,.8,1,.9,.1,.5],dtype=np.float32)
    env=SalesEnvContextual()
    try:
        outcome, trace=cycles.simulate_episode(env,lambda *_:2,state,73)
        other, other_trace=cycles.simulate_episode(env,lambda *_:2,state,73)
    finally:
        env.close()
    assert outcome==other and trace==other_trace
    assert 1<=outcome['steps']<=20
    assert sum(outcome['actions'])==sum(outcome['reactions'])==len(trace)
    assert trace[-1]['outcome']==outcome['outcome']
    assert trace[-1]['after']==outcome['final_state']
    assert all(event['reaction'] in ('positive','neutral','negative') for event in trace)


def test_expired_cycle_has_no_action_and_denominator_is_explicit():
    state=np.array([.5,.8,1,.9,.1,0],dtype=np.float32)
    env=SalesEnvContextual()
    expired, trace=cycles.simulate_episode(env,lambda *_:2,state,73)
    env.close()
    assert expired['outcome']=='expired_initial' and not trace and expired['steps']==0
    won={**expired,'outcome':'conversion','steps':2,'actions':[1,0,1,0,0],'reactions':[2,0,0,0]}
    summary=cycles.summarize([{'ppo':expired,'rule':expired},{'ppo':won,'rule':won}])
    assert summary['ppo']['conversion_rate_all']==50
    assert summary['ppo']['conversion_rate_active']==100
    assert summary['ppo']['prospects_by_action']['Email']==1


def test_local_sample_preserves_crm_and_emits_matched_traces():
    records=cycles.read_local()
    assert len(records)==1500 and len({r[cycles.SIM_ID] for r in records})==1500
    trace=io.StringIO()
    results=cycles.evaluate(records[:3],cycles.load_mapping(),False,trace)
    assert len(results)==3
    for result in results:
        assert result['simulation_only'] is True
        assert len(result['input_fields'])==11
        assert result['seed']==cycles.seed_for(result['simulation_id'])
        assert len(json.dumps(result))<4096
    rows=[json.loads(line) for line in trace.getvalue().splitlines()]
    assert len(rows)==6
    assert {r['policy'] for r in rows}=={'ppo','rule'}
    for a,b in zip(rows[::2],rows[1::2]):
        assert a['seed']==b['seed'] and a['simulation_id']==b['simulation_id']


def test_cycle_deployment_manifests_are_separate():
    here=Path(__file__).resolve().parents[1]/'deployment/salesforce'
    ns={'m':'http://soap.sforce.com/2006/04/metadata'}
    fields=ET.parse(here/'manifest/cycle-fields-package.xml')
    assert 'Lead.SmartSales_Cycle_Result__c' in {x.text for x in fields.findall('.//m:members',ns)}
    ui=ET.parse(here/'manifest/cycle-ui-package.xml')
    assert {'SmartSalesDashboardController','smartSalesDashboard','smartSalesRecommendation'} <= {x.text for x in ui.findall('.//m:members',ns)}
