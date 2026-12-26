"""Local-only read-only Salesforce bridge. Outputs an assistance draft, never publishes it."""
import argparse
import json
import os
import httpx
from deployment.salesforce.live_connector import HERE, LEAD_ID, sf_json, validate_mapping
from deployment.salesforce.adapter import to_crm_payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--org', required=True)
    parser.add_argument('--lead-id', required=True)
    parser.add_argument('--mode', choices=['analyze','generate','chat'], default='analyze')
    parser.add_argument('--question', default='')
    args = parser.parse_args()
    if not LEAD_ID.fullmatch(args.lead_id):
        parser.error('Invalid Lead Id')
    token = os.getenv('SMARTSALES_COPILOT_TOKEN')
    if not token:
        parser.error('Configure SMARTSALES_COPILOT_TOKEN')
    mapping = validate_mapping(json.loads((HERE / 'field_mapping.example.json').read_text(encoding='utf-8-sig')))
    fields = list(mapping.values()) + ['Company','Title','SmartSales_Review_Status__c','SmartSales_Recommendation__c']
    try:
        data = sf_json(args.org, ['data','query','--query', 'SELECT '+','.join(fields)+f" FROM Lead WHERE Id = '{args.lead_id}' LIMIT 1"])
        if len(data['records']) != 1:
            parser.error('Lead inaccessible or missing')
        lead = data['records'][0]
        # Do not transfer an approval from an old snapshot onto fresh inference.
        review = lead.get('SmartSales_Review_Status__c') or 'Pending'
        if review == 'Approved':
            try:
                snap = json.loads(lead.get('SmartSales_Recommendation__c') or '{}')
                if snap.get('version') != '4.0-contextual' or any(snap.get('inputs',{}).get(f) != lead.get(f) for f in mapping.values() if f != 'Id'):
                    review = 'Pending'
            except (ValueError, TypeError, AttributeError):
                review = 'Pending'
        payload = {'crm':to_crm_payload(lead,mapping),'company':lead.get('Company') or '',
                   'role':lead.get('Title') or '', 'review_status':review,
                   'question':args.question}
        with httpx.Client(timeout=40,trust_env=False) as client:
            result = client.post('http://127.0.0.1:8001/v4/copilot/'+args.mode,
                                 json=payload,headers={'Authorization':'Bearer '+token})
            result.raise_for_status()
        print(json.dumps(result.json(),ensure_ascii=True,indent=2))
    except (RuntimeError, ValueError, KeyError, httpx.HTTPError):
        parser.exit(1,'Copilot request failed. Verify Salesforce CLI login, fields and local API.\n')


if __name__ == '__main__':
    main()
