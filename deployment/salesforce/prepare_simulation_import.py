"""Prepare a stratified synthetic Lead import; no Salesforce requests."""
import argparse
import json
from pathlib import Path

import pandas as pd

from deployment.api.state_builder import CRMProspect
from deployment.salesforce.fictitious_profiles import profile

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / 'crm_simulation' / 'outputs_diverse_v3'
EXTERNAL_ID = 'SmartSales_Simulation_Id__c'


def prepare(cohort='pilot'):
    mapping = json.loads((HERE / 'field_mapping.example.json').read_text(encoding='utf-8-sig'))
    if cohort == 'pilot':
        source, expected = SOURCE, 500
        plans = [('crm_prospects_10000.csv', 50), ('crm_special_scenarios_1000.csv', 15)]
    elif cohort == 'v2':
        source, expected = SOURCE.parent / 'outputs_diverse_v2', 5500
        plans = [('crm_prospects_5000.csv', None), ('crm_special_scenarios_500.csv', None)]
    elif cohort == 'v2-sample':
        source, expected = SOURCE.parent / 'outputs_diverse_v2', 1000
        plans = [('crm_prospects_5000.csv', 100), ('crm_special_scenarios_500.csv', 30)]
    else:
        raise ValueError('Unknown simulation cohort')
    rows = []
    summary = []
    for filename, per_scenario in plans:
        frame = pd.read_csv(source / filename)
        for (dataset, scenario), group in frame.groupby(['dataset', 'scenario_type'], sort=True):
            selected = (group if per_scenario is None else group.sample(n=per_scenario, random_state=73)).sort_values('lead_id')
            summary.append({'dataset': dataset, 'scenario': scenario, 'count': len(selected)})
            for record in selected.to_dict('records'):
                prospect = CRMProspect.model_validate({key: record[key] for key in mapping}).model_dump()
                identifier = 'SMARTSALES-' + prospect['lead_id']
                rows.append({EXTERNAL_ID: identifier,
                             **profile(identifier),
                             'Description': f'SYNTHETIC TEST DATA ONLY | {dataset} | {scenario} | no real contact',
                             **{mapping[key]: value for key, value in prospect.items() if key != 'lead_id'}})
    data = pd.DataFrame(rows)
    assert len(data) == expected and data[EXTERNAL_ID].is_unique
    assert not data.isna().any().any()
    return data, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', choices=['pilot', 'v2', 'v2-sample'], default='pilot')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    data, summary = prepare(args.cohort)
    if args.output is None:
        args.output = HERE / 'data' / f'synthetic_leads_{len(data)}.csv'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, index=False, encoding='utf-8', lineterminator='\r\n')
    args.output.with_suffix('.json').write_text(json.dumps({'total': len(data), 'cohort': args.cohort, 'seed': 73 if args.cohort != 'v2' else None, 'scenarios': summary}, indent=2), encoding='utf-8')
    print(f'{len(data)} synthetic Leads prepared: {args.output}')


if __name__ == '__main__':
    main()
