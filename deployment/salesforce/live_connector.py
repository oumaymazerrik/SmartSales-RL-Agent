"""Read-only integration with an authenticated Salesforce organization via sf CLI."""
import argparse
import json
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from urllib.error import URLError

from pydantic import ValidationError

from deployment.api.state_builder import CRMProspect
from deployment.salesforce.adapter import request_recommendation, to_crm_payload

HERE = Path(__file__).resolve().parent
FIELD_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
ORG_ALIAS = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
LEAD_ID = re.compile(r"[A-Za-z0-9]{15}(?:[A-Za-z0-9]{3})?")


class ConnectorError(RuntimeError):
    pass


def validate_mapping(mapping):
    if not isinstance(mapping, dict) or set(mapping) != set(CRMProspect.model_fields):
        raise ConnectorError("Mapping must contain the 12 CRM inputs.")
    if any(not isinstance(name, str) or not FIELD_NAME.fullmatch(name) for name in mapping.values()):
        raise ConnectorError("Invalid Salesforce field API name.")
    if mapping['lead_id'] != 'Id' or len(set(mapping.values())) != len(mapping):
        raise ConnectorError("Use Id for lead_id and a different field for every input.")
    return mapping


def sf_json(org, arguments):
    if not ORG_ALIAS.fullmatch(org):
        raise ConnectorError("Invalid organization alias. Use letters, numbers, dots, underscores or hyphens.")
    executable = shutil.which('sf') or shutil.which('sf.cmd')
    if not executable:
        raise ConnectorError("Salesforce CLI (sf) not found. Install it and reopen the terminal.")
    try:
        proc = subprocess.run(
            [executable, *arguments, '--target-org', org, '--json'],
            capture_output=True, text=True, encoding='utf-8', timeout=120,
        )
        data = json.loads(proc.stdout)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        raise ConnectorError("Salesforce CLI failed or did not return JSON. Verify your installation and login.") from None
    if not isinstance(data, dict) or proc.returncode != 0 or data.get('status') != 0:
        # Do not forward arbitrary CLI diagnostics or potentially sensitive data.
        raise ConnectorError("Salesforce request failed. Verify the org alias, login and Lead read permissions.")
    result = data.get('result')
    if not isinstance(result, dict):
        raise ConnectorError("Unexpected Salesforce CLI response.")
    return result


def check_fields(org, mapping):
    validate_mapping(mapping)
    result = sf_json(org, ['sobject', 'describe', '--sobject', 'Lead'])
    if not result.get('queryable', False):
        raise ConnectorError("The Lead object is not queryable by this account.")
    fields = {field['name']: field for field in result.get('fields', [])}
    return [name for name in mapping.values() if name not in fields]


def build_query(mapping, limit=5, lead_id=None, simulation_only=False):
    validate_mapping(mapping)
    max_limit = 2000 if simulation_only else 100
    if type(limit) is not int or not 1 <= limit <= max_limit:
        raise ConnectorError(f"Limit must be between 1 and {max_limit}.")
    query = 'SELECT ' + ', '.join(mapping.values()) + ' FROM Lead'
    conditions = []
    if lead_id is not None:
        if not LEAD_ID.fullmatch(lead_id):
            raise ConnectorError("Lead Id must contain 15 or 18 alphanumeric characters.")
        conditions.append(f"Id = '{lead_id}'")
    if simulation_only:
        conditions.append('SmartSales_Simulation_Id__c != null')
    if conditions:
        query += ' WHERE ' + ' AND '.join(conditions)
    return query + f' LIMIT {limit}'


def read_leads(org, mapping, limit=5, lead_id=None, simulation_only=False):
    result = sf_json(org, ['data', 'query', '--query', build_query(mapping, limit, lead_id, simulation_only)])
    records = result.get('records')
    if not isinstance(records, list):
        raise ConnectorError("Unexpected Lead query response.")
    if result.get('totalSize', len(records)) != len(records):
        raise ConnectorError("Incomplete Lead query response; retry with a smaller limit.")
    return records


def recommend(records, mapping):
    results = []
    for record in records:
        try:
            payload = to_crm_payload(record, mapping)
        except (ValidationError, ValueError, TypeError):
            results.append({'lead_id': record.get('Id'), 'status': 'invalid_or_missing_crm_inputs'})
            continue
        response = request_recommendation(payload)
        results.append({'lead_id': payload['lead_id'], 'status': 'recommendation_received',
                        'recommendation': response['recommendation']})
    return results


def summarize(results):
    actions = ('Email', 'Call', 'Demo', 'Wait', 'Disqualify')
    raw, forwarded, flags = Counter(), Counter(), Counter()
    invalid, blocked = 0, 0
    for item in results:
        if item['status'] != 'recommendation_received':
            invalid += 1
            continue
        rec = item['recommendation']
        raw[rec['model_recommended_action']] += 1
        if rec['recommended_action'] is None:
            blocked += 1
        else:
            forwarded[rec['recommended_action']] += 1
        flags.update(rec['review_flags'])
    return {'records_read': len(results), 'predictions_received': len(results) - invalid,
            'invalid_crm_inputs': invalid, 'review_only': blocked,
            'raw_ppo_actions': {a: raw[a] for a in actions},
            'actions_pending_human_approval': {a: forwarded[a] for a in actions},
            'review_flags': dict(flags), 'salesforce_records_modified': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--org', required=True, help='Authenticated sf org alias')
    parser.add_argument('--mapping', type=Path, default=HERE / 'field_mapping.example.json')
    parser.add_argument('--check', action='store_true', help='Only check required fields, without reading Lead records')
    parser.add_argument('--limit', type=int, default=5)
    parser.add_argument('--lead-id')
    parser.add_argument('--simulation-only', action='store_true', help='Only query Leads with a SmartSales simulation identifier')
    parser.add_argument('--summary', action='store_true', help='Print aggregate action counts instead of individual recommendations')
    args = parser.parse_args()
    try:
        mapping = validate_mapping(json.loads(args.mapping.read_text(encoding='utf-8-sig')))
        missing = check_fields(args.org, mapping)
        if missing:
            raise ConnectorError('Missing or inaccessible Lead fields: ' + ', '.join(missing))
        if args.check:
            print(json.dumps({'org': args.org, 'status': 'fields_verified', 'fields': len(mapping)}))
            return 0
        records = read_leads(args.org, mapping, args.limit, args.lead_id, args.simulation_only)
        results = recommend(records, mapping)
        report = summarize(results) if args.summary else {'records_read': len(records), 'results': results}
        print(json.dumps({'org': args.org, **report}, indent=2))
        return 0
    except ConnectorError as exc:
        parser.exit(1, f'Error: {exc}\n')
    except (URLError, TimeoutError):
        parser.exit(1, 'Error: local V4 API request failed. Check that FastAPI is running on port 8001.\n')
    except (OSError, ValueError, KeyError):
        parser.exit(1, 'Error: invalid mapping or unexpected response. Check the mapping file and API contract.\n')


if __name__ == '__main__':
    raise SystemExit(main())
