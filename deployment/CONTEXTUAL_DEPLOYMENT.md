# Contextual PPO: CRM prototype and deployment

## Result
Selected checkpoint seed 73 (100,000 PPO steps), after comparing the five
validated contextual checkpoints on 5,500 synthetic CRM snapshots. The
selection prioritizes zero active harmful-contact and affordability flags,
then minimizes ready-lead review flags: 23/105 (21.9%), versus 42–50 for
the other seeds. This is a heuristic selection on synthetic snapshots,
not a measurement of real sales outcomes. This seed has lower conversion
on the selection sample (53%) than seed 75 (56.4%); the trade-off was
intentional.

Fresh validation on 1,000 new synthetic episodes: 52.7% conversion,
0.1% churn, 23.4% timeout, 0% unjustified disqualification; rule reference
43.9% conversion and 3% churn on the same seeds. All five actions used.
CRM: 5,414 active, 86 expired; 4,077 active records have budget below price,
explaining the large number of disqualification recommendations (3,018).
These are decisions to review, not automatic CRM updates.

Audit artifacts: deployment/validation/contextual/
- checkpoint_comparison.csv
- independent_simulation.json
- crm_audit.json
- active_crm_scenarios.csv
- crm_review_queue.csv

The weights-only export and SHA-256 metadata are in deployment/models/.
V3.1 model files and original API routes remain unchanged.

## Local API
From the project root:
```powershell
.venv\Scripts\python.exe -m uvicorn deployment.api.main:app --host 127.0.0.1 --port 8001
```
Interactive API docs: http://127.0.0.1:8001/docs

- GET /v4/health
- GET /v4/model/info
- POST /v4/predict (six normalized variables)
- POST /v4/predict/crm (12 CRM fields, StateBuilder)
- Original /predict and /predict/crm remain v3.1 for rollback/comparison.

Raw greedy choice is model_recommended_action. recommended_action is
null when review gates flag an expired cycle, high-fatigue contact,
affordable disqualification, or ready-lead concern. All responses require
human review; automatic_execution_allowed is always false. Softmax
values express policy action probabilities, not conversion probabilities.
The critic estimates synthetic shaped discounted reward, not money.
This API is an unauthenticated localhost prototype; do not expose it
publicly.

## Salesforce-shaped mock integration
Use a second PowerShell terminal with API running:
```powershell
.venv\Scripts\python.exe -m deployment.salesforce.adapter
```
The adapter maps a synthetic Salesforce-shaped Lead JSON to the CRM
request schema and calls the local /v4/predict/crm endpoint. The illustrative
field API names in deployment/salesforce/field_mapping.example.json must
be mapped to an actual org's field names before connecting to Salesforce.
No live org has been accessed, no Salesforce credentials are required
for the mock, and no real records are written. A live integration requires
an authorized org/sandbox, field mapping, authenticated access to a secured
API and an explicit human approval workflow.

## Read-only Salesforce connector

The first live integration uses the Salesforce CLI OAuth login and read-only
Lead metadata/SOQL queries, then sends validated CRM inputs to the local V4 API.
See [the Salesforce guide](salesforce/README.md). This connector has not yet
been verified against a live authenticated organization; server deployment and
Salesforce write-back are separate future steps.

## Tests
```powershell
.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider
```
