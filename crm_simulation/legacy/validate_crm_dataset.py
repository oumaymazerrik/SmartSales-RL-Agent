"""SmartSales-RL-Agent — validate 5,000 CRM profiles and 500 special cases.

Run at repository root, after generate_crm_prospects.py:
    python -m crm_simulation.legacy.validate_crm_dataset

Structural checks do not establish real-world realism or PPO performance.
"""

import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from deployment.api.state_builder import CRMProspect, StateBuilder

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "crm_simulation" / "outputs"
STANDARD_FILE = OUTPUT / "crm_prospects_5000.csv"
SPECIAL_FILE = OUTPUT / "crm_special_scenarios_500.csv"
STATES_FILE = OUTPUT / "crm_initial_states.csv"

EXPECTED_STANDARD = 5000
EXPECTED_SPECIAL_PER_CATEGORY = 50
EXPECTED_CATEGORIES = (
    "highly_interested", "insufficient_budget", "over_contacted",
    "silent_prospect", "urgent_deadline", "contradictory_signals",
    "ready_to_buy", "low_potential", "hesitant_prospect",
    "promising_but_fatigued",
)
STATE_FIELDS = (
    "engagement", "interest", "budget", "readiness", "fatigue", "remaining_time"
)


def load_rows(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run generate_crm_prospects.py first.")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def validate_record(row):
    crm = CRMProspect(**{name: row[name] for name in CRMProspect.model_fields})
    if crm.emails_replied > crm.emails_opened:
        raise ValueError("More replies than opened emails")
    if crm.days_remaining > crm.sales_cycle_days:
        raise ValueError("Remaining days exceed total cycle")
    if crm.contacts_last_7_days == 0 and crm.days_since_last_contact < 7:
        raise ValueError("No recent contacts but last contact under 7 days")
    if crm.contacts_last_7_days > 0 and crm.days_since_last_contact > 6:
        raise ValueError("Recent contacts but last contact over 6 days")
    state = StateBuilder.build(crm)
    if set(state) != set(STATE_FIELDS):
        raise ValueError(f"Unexpected PPO state fields: {list(state)}")
    for name in STATE_FIELDS:
        value = float(state[name])
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid PPO {name}: {value}")
    return state


def main():
    print("\n=== SMARTSALES CRM DATA VALIDATION ===")
    standard = load_rows(STANDARD_FILE)
    special = load_rows(SPECIAL_FILE)
    exported_states = load_rows(STATES_FILE)
    errors = []

    if len(standard) != EXPECTED_STANDARD:
        errors.append(f"Standard dataset: expected {EXPECTED_STANDARD}, got {len(standard)}")
    expected_special = EXPECTED_SPECIAL_PER_CATEGORY * len(EXPECTED_CATEGORIES)
    if len(special) != expected_special:
        errors.append(f"Special dataset: expected {expected_special}, got {len(special)}")
    if len(exported_states) != len(standard) + len(special):
        errors.append("PPO state dataset length does not match CRM records")

    scenarios = Counter(row.get("scenario_type", "") for row in special)
    for scenario in EXPECTED_CATEGORIES:
        if scenarios[scenario] != EXPECTED_SPECIAL_PER_CATEGORY:
            errors.append(f"{scenario}: expected {EXPECTED_SPECIAL_PER_CATEGORY}, "
                          f"got {scenarios[scenario]}")
    for scenario in scenarios:
        if scenario not in EXPECTED_CATEGORIES:
            errors.append(f"Unexpected scenario category: {scenario}")

    records = standard + special
    ids = [row.get("lead_id") for row in records]
    if len(ids) != len(set(ids)):
        errors.append("Duplicate CRM lead IDs")
    state_index = {row.get("lead_id"): row for row in exported_states}
    if len(state_index) != len(exported_states):
        errors.append("Duplicate PPO state IDs")
    if set(state_index) != set(ids):
        errors.append("PPO state IDs differ from CRM lead IDs")

    valid = 0
    for record in records:
        lead_id = record.get("lead_id", "(missing)")
        try:
            computed = validate_record(record)
            exported = state_index.get(lead_id)
            if exported is None:
                raise ValueError("Missing exported PPO state")
            for name in STATE_FIELDS:
                if not math.isclose(float(exported[name]), float(computed[name]),
                                    rel_tol=1e-9, abs_tol=1e-9):
                    raise ValueError(f"Exported {name} disagrees with StateBuilder")
            expected_kind = "special" if "scenario_type" in record else "standard"
            if exported.get("dataset") != expected_kind:
                raise ValueError("Incorrect dataset classification")
            if expected_kind == "special" and exported.get("scenario_type") != record["scenario_type"]:
                raise ValueError("Incorrect scenario label in states")
            valid += 1
        except (ValueError, KeyError, TypeError, AssertionError) as err:
            errors.append(f"{lead_id}: {err}")

    stats = {}
    if valid == len(records) and standard:
        for name in STATE_FIELDS:
            samples = [float(state_index[row["lead_id"]][name]) for row in standard]
            stats[name] = {"mean": round(statistics.mean(samples), 4),
                           "min": round(min(samples), 4),
                           "max": round(max(samples), 4)}

    report = {
        "standard_prospects": len(standard),
        "special_scenarios": len(special),
        "state_records": len(exported_states),
        "valid_records": valid,
        "error_count": len(errors),
        "scenario_coverage": dict(scenarios),
        "standard_state_statistics": stats,
        "errors": errors[:100],
        "scope": "Structure and StateBuilder consistency only, not customer realism",
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "validation_report.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Standard prospects:", len(standard))
    print("Special scenarios:", len(special))
    print("PPO state records:", len(exported_states))
    print("Valid records:", valid)
    print("Errors:", len(errors))
    print("Report:", path)
    if errors:
        for err in errors[:15]:
            print("ERROR:", err)
        raise SystemExit(1)
    print("ALL CRM VALIDATIONS PASSED")


if __name__ == "__main__":
    main()
