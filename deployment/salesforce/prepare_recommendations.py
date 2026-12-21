"""Export first-time recommendations for synthetic Salesforce Leads (no direct writes)."""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError

from deployment.salesforce.adapter import request_recommendation, to_crm_payload
from deployment.salesforce.live_connector import ConnectorError, LEAD_ID, sf_json, validate_mapping

HERE = Path(__file__).resolve().parent
SNAPSHOT = 'SmartSales_Recommendation__c'
REVIEW = 'SmartSales_Review_Status__c'
SIMULATION = 'SmartSales_Simulation_Id__c'
ACTIONS = ('Email', 'Call', 'Demo', 'Wait', 'Disqualify')
STATES = ('engagement', 'interest', 'budget', 'readiness', 'fatigue', 'remaining_time')


def load_mapping():
    return validate_mapping(json.loads((HERE / 'field_mapping.example.json').read_text(encoding='utf-8-sig')))


def read_candidates(org, mapping):
    fields = ', '.join([*mapping.values(), SIMULATION, SNAPSHOT, REVIEW])
    query = (f'SELECT {fields} FROM Lead WHERE {SIMULATION} != null '
             f'AND {REVIEW} = null ORDER BY Id LIMIT 2000')
    result = sf_json(org, ['data', 'query', '--query', query])
    records = result.get('records')
    if not isinstance(records, list) or result.get('totalSize', len(records)) != len(records):
        raise ConnectorError('Incomplete Salesforce query result.')
    return records


def build_snapshot(record, mapping, response):
    payload = to_crm_payload(record, mapping)
    rec = response['recommendation']
    state = response['normalized_state']
    if (response['lead_id'] != payload['lead_id'] or rec['model_version'] != '4.0-contextual'
            or rec['automatic_execution_allowed'] is not False or rec['human_review_required'] is not True
            or set(rec['action_probabilities']) != set(ACTIONS) or set(state) != set(STATES)
            or rec['model_recommended_action'] not in ACTIONS
            or rec['recommended_action'] not in (*ACTIONS, None)):
        raise ConnectorError('Unexpected V4 recommendation contract.')
    return {
        'version': rec['model_version'], 'computed_at': datetime.now(timezone.utc).isoformat(),
        'simulation_id': record[SIMULATION],
        'raw_action': rec['model_recommended_action'], 'action': rec['recommended_action'],
        'probabilities': rec['action_probabilities'], 'state': state, 'flags': rec['review_flags'],
        'inputs': {mapping[key]: value for key, value in payload.items() if key != 'lead_id'},
        'human_review_required': True, 'automatic_execution_allowed': False,
    }


def prepare_rows(records, mapping, limit):
    if not 1 <= limit <= 1500:
        raise ConnectorError('Limit must be between 1 and 1500.')
    rows = []
    invalid = skipped = 0
    seen = set()
    for record in records:
        lead_id = record.get('Id', '')
        if (not isinstance(lead_id, str) or not lead_id.startswith('00Q') or not LEAD_ID.fullmatch(lead_id)
                or not str(record.get(SIMULATION, '')).startswith('SMARTSALES-')
                or record.get(SNAPSHOT) or record.get(REVIEW) or lead_id in seen):
            skipped += 1
            continue
        seen.add(lead_id)
        try:
            payload = to_crm_payload(record, mapping)
        except (ValueError, TypeError):
            invalid += 1
            continue
        response = request_recommendation(payload)
        snapshot = build_snapshot(record, mapping, response)
        rows.append({'Id': lead_id, SNAPSHOT: json.dumps(snapshot, allow_nan=False, separators=(',', ':'))})
        if len(rows) >= limit:
            break
    return rows, {'prepared': len(rows), 'invalid': invalid, 'skipped': skipped}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--org', required=True)
    parser.add_argument('--limit', type=int, default=5)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        mapping = load_mapping()
        rows, stats = prepare_rows(read_candidates(args.org, mapping), mapping, args.limit)
        if not rows:
            print(json.dumps(stats))
            return 0
        suffix = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
        path = args.output or HERE / 'local_results' / f'recommendations_{suffix}.csv'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=['Id', SNAPSHOT], lineterminator='\r\n')
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps({**stats, 'file': str(path.resolve()), 'salesforce_records_modified': 0}, indent=2))
        return 0
    except (ConnectorError, URLError, ValueError, KeyError, OSError) as exc:
        parser.exit(1, f'Export failed ({type(exc).__name__}). Check Salesforce fields, API and output path.\n')


if __name__ == '__main__':
    raise SystemExit(main())
