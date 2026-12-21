"""Evaluate full fictitious sales cycles from Salesforce Leads or the matching local demo.

No commercial action or CRM mutation is performed. Live mode prepares an Id-only
update CSV with a separate simulation result field; local mode cannot be uploaded.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from crm_simulation.evaluate_cohorts import greedy_numpy
from deployment.api.contextual import load_contextual
from deployment.api.state_builder import CRMProspect, StateBuilder
from deployment.salesforce.adapter import to_crm_payload
from deployment.salesforce.fictitious_profiles import SIMULATION_ID
from deployment.salesforce.live_connector import ConnectorError, LEAD_ID, sf_json
from deployment.salesforce.prepare_recommendations import load_mapping
from experiments.optimization.run_contextual import contextual_rules
from experiments.optimization.sales_env_candidate import ACTIONS, FIELDS
from experiments.optimization.sales_env_contextual import SalesEnvContextual

HERE = Path(__file__).resolve().parent
SIM_ID = 'SmartSales_Simulation_Id__c'
RESULT = 'SmartSales_Cycle_Result__c'
OUTCOMES = ('conversion','churn','timeout','qualified_disqualification','unjustified_disqualification','expired_initial')
REACTIONS = ('positive','neutral','negative','not_applicable')


def seed_for(identifier):
    return int.from_bytes(hashlib.sha256(('cycle-v1:' + identifier).encode()).digest()[:4], 'big')


def values(state):
    return [round(float(x), 6) for x in state]


def simulate_episode(env, policy, initial, seed):
    counts, reactions = [0]*5, [0]*4
    trace = []
    if initial[5] <= 0:
        return {'outcome':'expired_initial','actions':counts,'reactions':reactions,'steps':0,
                'final_state':values(initial),'reward':0.0,'cost':0.0}, trace
    obs, _ = env.reset(seed=seed, options={'state':initial})
    rng = np.random.default_rng(seed + 1234567)
    reward_total = cost_total = 0.0
    for step in range(env.max_steps):
        before = values(obs)
        action = int(policy(obs, step, rng))
        obs, reward, terminated, truncated, info = env.step(action)
        counts[action] += 1
        reaction = info['reaction'] if info['reaction'] is not None else 3
        reactions[reaction] += 1
        reward_total += reward; cost_total += info['cost']
        trace.append({'step':step+1,'action':ACTIONS[action],'reaction':REACTIONS[reaction],
                      'before':before,'after':values(obs),'reward':round(float(reward),6),'outcome':info['outcome']})
        if terminated or truncated:
            return {'outcome':info['outcome'],'actions':counts,'reactions':reactions,'steps':len(trace),
                    'final_state':values(obs),'reward':round(reward_total,6),'cost':round(cost_total,6)}, trace
    raise RuntimeError('Simulation did not terminate')


def read_live(org, mapping):
    fields = ', '.join([*mapping.values(), SIM_ID, 'Description'])
    result = sf_json(org, ['data','query','--query',f'SELECT {fields} FROM Lead WHERE {SIM_ID} != null ORDER BY Id LIMIT 2001'])
    records = result.get('records')
    if not isinstance(records,list) or result.get('totalSize',len(records)) != len(records) or len(records)>2000:
        raise ConnectorError('Incomplete or oversized Lead query result')
    return records


def read_local():
    rows = []
    for name in ('synthetic_leads_500.csv','synthetic_leads_1000.csv'):
        with (HERE/'data'/name).open(encoding='utf-8-sig',newline='') as file:
            for row in csv.DictReader(file):
                rows.append({'Id':row[SIM_ID], **row})
    return rows


def summarize(results):
    report = {}
    for policy in ('ppo','rule'):
        episodes = [row[policy] for row in results]
        outcomes = Counter(x['outcome'] for x in episodes)
        active = len(episodes)-outcomes['expired_initial']
        report[policy] = {'prospects':len(episodes),'active':active,
            'outcomes':{k:outcomes[k] for k in OUTCOMES},
            'conversion_rate_all':round(100*outcomes['conversion']/len(episodes),4) if episodes else None,
            'conversion_rate_active':round(100*outcomes['conversion']/active,4) if active else None,
            'simulated_actions':{a:sum(x['actions'][i] for x in episodes) for i,a in enumerate(ACTIONS)},
            'prospects_by_action':{a:sum(x['actions'][i]>0 for x in episodes) for i,a in enumerate(ACTIONS)},
            'simulated_reactions':{a:sum(x['reactions'][i] for x in episodes) for i,a in enumerate(REACTIONS)},
            'total_steps':sum(x['steps'] for x in episodes)}
    return report


def evaluate(records, mapping, live, trace_file):
    torch.set_num_threads(2)
    model, meta = load_contextual()
    ppo = greedy_numpy(model)
    env = SalesEnvContextual()
    results = []
    seen = set()
    try:
        for record in records:
            identifier = record.get(SIM_ID)
            lead_id = record.get('Id')
            if (not isinstance(identifier,str) or not SIMULATION_ID.fullmatch(identifier)
                or not str(record.get('Description','')).startswith('SYNTHETIC TEST DATA ONLY | ')
                or identifier in seen or (live and (not isinstance(lead_id,str) or not lead_id.startswith('00Q') or not LEAD_ID.fullmatch(lead_id)))):
                raise ConnectorError('Unexpected/duplicate/non-synthetic Lead; no upload prepared')
            seen.add(identifier)
            payload = to_crm_payload(record,mapping)
            state = StateBuilder.build(CRMProspect.model_validate(payload))
            initial = np.asarray([state[f] for f in FIELDS],dtype=np.float32)
            seed = seed_for(identifier)
            row = {'id':lead_id,'simulation_id':identifier,'version':meta['model_version'],'schema':1,'seed':seed,
                   'input_fields':{mapping[k]:v for k,v in payload.items() if k!='lead_id'},
                   'initial_state':values(initial),'simulation_only':True}
            for name,policy in [('ppo',ppo),('rule',contextual_rules)]:
                outcome, trace = simulate_episode(env,policy,initial,seed)
                row[name] = outcome
                trace_file.write(json.dumps({'simulation_id':identifier,'policy':name,'seed':seed,'events':trace},allow_nan=False)+'\n')
            results.append(row)
    finally:
        env.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--org'); source.add_argument('--local-demo',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--expected',type=int,default=1500)
    args = parser.parse_args()
    try:
        mapping = load_mapping()
        records = read_live(args.org,mapping) if args.org else read_local()
        if len(records) != args.expected: raise ConnectorError(f'Expected {args.expected} Leads, received {len(records)}')
        args.output.mkdir(parents=True,exist_ok=False)
        with (args.output/'reaction_traces.jsonl').open('x',encoding='utf-8') as trace_file:
            results = evaluate(records,mapping,bool(args.org),trace_file)
        report = {'source':'Salesforce synthetic Leads' if args.org else 'local synthetic demo cohort',
                  'model':'4.0-contextual','episodes':2*len(results),'real_actions_executed':0,
                  'note':'Counterfactual synthetic cycles; no human approval or operational gates are applied to rollouts.',
                  'metrics':summarize(results)}
        (args.output/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        with (args.output/'episodes.jsonl').open('x',encoding='utf-8') as file:
            for row in results: file.write(json.dumps(row,allow_nan=False)+'\n')
        if args.org:
            with (args.output/'cycle_results.csv').open('x',encoding='utf-8',newline='') as file:
                writer = csv.DictWriter(file,fieldnames=['Id',RESULT],lineterminator='\r\n'); writer.writeheader()
                for row in results:
                    snapshot = {k:v for k,v in row.items() if k!='id'}
                    text = json.dumps(snapshot,separators=(',',':'),allow_nan=False)
                    if len(text)>4096: raise ConnectorError('Simulation snapshot too large')
                    writer.writerow({'Id':row['id'],RESULT:text})
        print(json.dumps(report,indent=2))
        return 0
    except (ConnectorError,ValueError,OSError,RuntimeError) as exc:
        parser.exit(1,f'Simulation failed: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
