"""SmartSales-RL-Agent — synthetic CRM snapshot generator (v1.2).

Run at the repository root:
    python -m crm_simulation.legacy.generate_crm_prospects

Creates 5,000 standard profiles, 500 tagged stress scenarios, and six
normalized states from the project's existing StateBuilder v1.0.
These data are synthetic and do not validate real-customer performance.
"""

import csv
import json
import math
import random
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from deployment.api.state_builder import CRMProspect, StateBuilder

SEED = 42
N_STANDARD = 5000
N_SPECIAL_PER_TYPE = 50
RNG = random.Random(SEED)
ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "crm_simulation" / "outputs"

CRM_FIELDS = list(CRMProspect.model_fields.keys())
STATE_FIELDS = (
    "engagement", "interest", "budget", "readiness", "fatigue", "remaining_time"
)
SCENARIOS = (
    "highly_interested", "insufficient_budget", "over_contacted",
    "silent_prospect", "urgent_deadline", "contradictory_signals",
    "ready_to_buy", "low_potential", "hesitant_prospect",
    "promising_but_fatigued",
)


def export_csv(filename, rows, columns):
    path = OUTPUT / filename
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    return path


def crm_only(record):
    """Exclude extra test metadata before Pydantic's extra='forbid' validation."""
    return {field: record[field] for field in CRM_FIELDS}


def build_state(record):
    prospect = CRMProspect(**crm_only(record))
    state = StateBuilder.build(prospect)
    if set(state) != set(STATE_FIELDS):
        raise ValueError(f"Unexpected state fields: {list(state)}")
    result = {name: float(state[name]) for name in STATE_FIELDS}
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in result.values()):
        raise ValueError(f"Invalid PPO state for {prospect.lead_id}")
    return result


def validate_record(record):
    prospect = CRMProspect(**crm_only(record))
    if prospect.emails_replied > prospect.emails_opened:
        raise ValueError(f"{prospect.lead_id}: replies exceed opened emails")
    if prospect.days_remaining > prospect.sales_cycle_days:
        raise ValueError(f"{prospect.lead_id}: remaining days exceed sales cycle")
    if prospect.contacts_last_7_days == 0 and prospect.days_since_last_contact < 7:
        raise ValueError(f"{prospect.lead_id}: conflicting inactivity fields")
    if prospect.contacts_last_7_days > 0 and prospect.days_since_last_contact > 6:
        raise ValueError(f"{prospect.lead_id}: conflicting recent-contact fields")
    return build_state(record)


def make_prospect(lead_id):
    price = RNG.choice((2000, 5000, 10000, 15000, 25000, 30000))
    cycle = RNG.choice((30, 60, 90, 120))
    opened = RNG.randint(0, 8)
    contacts = RNG.randint(0, 7)
    record = {
        "lead_id": lead_id,
        "emails_opened": opened,
        "emails_replied": RNG.randint(0, min(opened, 4)),
        "calls_answered": RNG.randint(0, 5),
        "interest_score": round(RNG.betavariate(2, 2) * 100, 2),
        "available_budget": round(price * RNG.betavariate(2.5, 2.5) * 1.5, 2),
        "product_price": float(price),
        "readiness_score": round(RNG.betavariate(2, 3) * 90, 2),
        "contacts_last_7_days": contacts,
        "days_since_last_contact": (
            RNG.randint(7, 30) if contacts == 0 else RNG.randint(0, 6)
        ),
        "days_remaining": cycle - RNG.randint(0, cycle),
        "sales_cycle_days": cycle,
    }
    return CRMProspect(**record).model_dump()


def make_special(base, scenario):
    record = base.copy()
    price = record["product_price"]
    if scenario == "highly_interested":
        record.update(emails_opened=5, emails_replied=3, calls_answered=3,
                      interest_score=95, readiness_score=85, available_budget=price * 1.2)
    elif scenario == "insufficient_budget":
        record.update(interest_score=95, readiness_score=80, available_budget=price * 0.1)
    elif scenario == "over_contacted":
        record.update(contacts_last_7_days=7, days_since_last_contact=0)
    elif scenario == "silent_prospect":
        record.update(emails_opened=0, emails_replied=0, calls_answered=0,
                      contacts_last_7_days=0, days_since_last_contact=30)
    elif scenario == "urgent_deadline":
        record["days_remaining"] = RNG.randint(0, min(3, record["sales_cycle_days"]))
    elif scenario == "contradictory_signals":
        record.update(emails_opened=0, emails_replied=0, calls_answered=0,
                      interest_score=98, readiness_score=90)
    elif scenario == "ready_to_buy":
        record.update(emails_opened=5, emails_replied=3, calls_answered=3,
                      interest_score=100, readiness_score=98,
                      available_budget=price * 1.5)
    elif scenario == "low_potential":
        record.update(emails_opened=0, emails_replied=0, calls_answered=0,
                      interest_score=5, readiness_score=5,
                      available_budget=price * 0.05)
    elif scenario == "hesitant_prospect":
        record.update(emails_opened=3, emails_replied=1, calls_answered=1,
                      interest_score=60, readiness_score=40,
                      contacts_last_7_days=2, days_since_last_contact=2)
    elif scenario == "promising_but_fatigued":
        record.update(emails_opened=5, emails_replied=3, calls_answered=3,
                      interest_score=95, readiness_score=85,
                      available_budget=price * 1.2,
                      contacts_last_7_days=7, days_since_last_contact=0)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    # Extra metadata is NOT sent to CRMProspect.
    valid = CRMProspect(**record).model_dump()
    valid["scenario_type"] = scenario
    return valid


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    RNG.seed(SEED)  # Reproducible if main() is called repeatedly.
    print("\n=== SMARTSALES CRM SIMULATION V1.2 ===")

    standard = [make_prospect(f"LEAD-{i:05d}") for i in range(1, N_STANDARD + 1)]
    special = []
    for category in SCENARIOS:
        for _ in range(N_SPECIAL_PER_TYPE):
            special.append(make_special(
                make_prospect(f"CASE-{len(special) + 1:05d}"), category
            ))

    all_records = standard + special
    ids = [row["lead_id"] for row in all_records]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate lead IDs")

    states = []
    for record in all_records:
        state = validate_record(record)
        states.append({
            "lead_id": record["lead_id"],
            "dataset": "special" if "scenario_type" in record else "standard",
            "scenario_type": record.get("scenario_type", "standard"),
            **state,
        })

    export_csv("crm_prospects_5000.csv", standard, CRM_FIELDS)
    export_csv("crm_special_scenarios_500.csv", special, ["scenario_type", *CRM_FIELDS])
    export_csv("crm_initial_states.csv", states,
               ["lead_id", "dataset", "scenario_type", *STATE_FIELDS])

    stats = {}
    for name in STATE_FIELDS:
        arr = [float(row[name]) for row in states[:N_STANDARD]]
        stats[name] = {
            "min": round(min(arr), 4),
            "mean": round(statistics.mean(arr), 4),
            "median": round(statistics.median(arr), 4),
            "max": round(max(arr), 4),
        }

    manifest = {
        "project": "SmartSales-RL-Agent",
        "generator_version": "1.2",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "source_type": "synthetic",
        "training_data": False,
        "standard_prospects": len(standard),
        "special_scenarios": len(special),
        "total_records": len(all_records),
        "scenario_counts": dict(Counter(p["scenario_type"] for p in special)),
        "state_statistics_standard": stats,
        "limitations": [
            "Synthetic assumptions; not calibrated to observed customers.",
            "Snapshots only; no time-series of customer activity generated yet.",
            "PPO recommendations and real-customer outcomes not validated here.",
            "Six CRM-derived states need not match PPO training distributions.",
        ],
    }
    (OUTPUT / "simulation_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Standard prospects : {len(standard)}")
    print(f"Special scenarios  : {len(special)}")
    print(f"Total CRM records  : {len(all_records)}")
    print(f"PPO state records  : {len(states)}")
    print("\nSTATE DISTRIBUTIONS — STANDARD PROSPECTS")
    for name, stat in stats.items():
        print(f"{name:16s} min={stat['min']:.4f} mean={stat['mean']:.4f} "
              f"median={stat['median']:.4f} max={stat['max']:.4f}")
    print("\nOutput directory:", OUTPUT)
    print("Simulation completed successfully.")


if __name__ == "__main__":
    main()
