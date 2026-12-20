"""Read-only Salesforce-shaped JSON -> contextual API contract adapter.

Example field names are illustrative, not discovered in a live Salesforce org.
No Salesforce authentication, data retrieval or write is performed.
"""
import argparse
import json
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.parse import urlsplit
from deployment.api.state_builder import CRMProspect
HERE=Path(__file__).resolve().parent

def to_crm_payload(record,mapping):
    expected=set(CRMProspect.model_fields)
    if set(mapping)!=expected or len(set(mapping.values()))!=len(mapping):
        raise ValueError("Field mapping must contain each required CRM field exactly once")
    missing=[api_name for api_name in mapping.values() if api_name not in record]
    if missing: raise ValueError("Missing mapped fields: "+", ".join(missing))
    return CRMProspect.model_validate({k:record[v] for k,v in mapping.items()}).model_dump()

def request_recommendation(payload,url="http://127.0.0.1:8001/v4/predict/crm"):
    parts=urlsplit(url)
    if parts.scheme!="http" or parts.hostname not in ("127.0.0.1","localhost","::1") or parts.path!="/v4/predict/crm":
        raise ValueError("Prototype adapter only supports the local, versioned contextual API")
    req=Request(url,data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"},method="POST")
    with urlopen(req,timeout=10) as response:
        return json.load(response)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--record",type=Path,default=HERE/"lead.example.json")
    p.add_argument("--mapping",type=Path,default=HERE/"field_mapping.example.json")
    p.add_argument("--url",default="http://127.0.0.1:8001/v4/predict/crm")
    p.add_argument("--payload-only",action="store_true")
    a=p.parse_args()
    payload=to_crm_payload(json.loads(a.record.read_text(encoding="utf-8-sig")),json.loads(a.mapping.read_text(encoding="utf-8-sig")))
    print(json.dumps(payload if a.payload_only else request_recommendation(payload,a.url),indent=2))
if __name__=="__main__": main()
