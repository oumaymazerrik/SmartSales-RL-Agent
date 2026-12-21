"""Prepare identity-only CSV updates for the imported 1,500 synthetic Leads."""
import argparse
import csv
import json
from pathlib import Path

from deployment.salesforce.fictitious_profiles import PROFILE_FIELDS, OPTIONAL_OPTOUT_FIELDS, SIMULATION_ID, profile
from deployment.salesforce.live_connector import ConnectorError, LEAD_ID, sf_json

HERE = Path(__file__).resolve().parent
EXTERNAL_ID = 'SmartSales_Simulation_Id__c'
ALL_FIELDS = (*PROFILE_FIELDS, *OPTIONAL_OPTOUT_FIELDS)


def writable_fields(org):
    result = sf_json(org, ['sobject', 'describe', '--sobject', 'Lead'])
    if not result.get('updateable'):
        raise ConnectorError('This Salesforce account cannot update Leads')
    writable = {item['name'] for item in result.get('fields', []) if item.get('updateable') is True}
    required = {'FirstName', 'LastName', 'Company'}
    if not required <= writable:
        raise ConnectorError('Missing writable name fields: ' + ', '.join(sorted(required - writable)))
    return tuple(field for field in ALL_FIELDS if field in writable)


def read_synthetic(org):
    data = sf_json(org, ['data', 'query', '--query',
        f'SELECT Id, {EXTERNAL_ID}, Description FROM Lead WHERE {EXTERNAL_ID} != null LIMIT 2000'])
    records = data.get('records')
    if not isinstance(records, list) or data.get('totalSize', len(records)) != len(records):
        raise ConnectorError('Incomplete Lead query response')
    return records


def prepare_updates(records, fields=PROFILE_FIELDS):
    if not set(fields) <= set(ALL_FIELDS):
        raise ConnectorError('Unsupported profile field')
    rows, skipped, seen = [], 0, set()
    for record in records:
        lead_id = record.get('Id')
        sim_id = record.get(EXTERNAL_ID)
        description = record.get('Description')
        # Only records from the known synthetic import, not any other Leads.
        if (not isinstance(lead_id, str) or not lead_id.startswith('00Q') or not LEAD_ID.fullmatch(lead_id)
            or not isinstance(sim_id, str) or not SIMULATION_ID.fullmatch(sim_id)
            or not isinstance(description, str) or not description.startswith('SYNTHETIC TEST DATA ONLY | ')
            or lead_id in seen):
            skipped += 1
            continue
        seen.add(lead_id)
        identity = profile(sim_id, include_optouts=True)
        rows.append({'Id': lead_id, **{field: identity[field] for field in fields}})
    return rows, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--org', required=True)
    parser.add_argument('--output', type=Path, default=HERE/'local_results'/'lead_identities.csv')
    args = parser.parse_args()
    try:
        fields = writable_fields(args.org)
        rows, skipped = prepare_updates(read_synthetic(args.org), fields)
        if not rows:
            print(json.dumps({'prepared': 0, 'skipped': skipped})); return 0
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=['Id', *fields], lineterminator='\r\n')
            writer.writeheader(); writer.writerows(rows)
        print(json.dumps({'prepared': len(rows), 'skipped': skipped, 'file': str(args.output.resolve()),
                          'fields_included': list(fields), 'fields_unavailable': [f for f in ALL_FIELDS if f not in fields],
                          'salesforce_records_modified': 0}, indent=2))
        return 0
    except (ConnectorError, OSError, ValueError) as exc:
        parser.exit(1, f'Identity export failed: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
