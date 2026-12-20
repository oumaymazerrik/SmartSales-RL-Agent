"""SmartSales RL Agent: reproducible, illustrative CRM activity history.

Run from the repository root, after generate_crm_prospects.py:
    python -m crm_simulation.legacy.generate_crm_activities

The activity log is NOT a reconstruction of all aggregate email/call counters.
It preserves contacts_last_7_days and days_since_last_contact for each lead,
but email_opened/replied/calls_answered from the initial CRM snapshot are
independent aggregate inputs. Use this log for integration prototyping,
not for independently calculating those fields or proving RL accuracy.
"""

import csv
import json
import random
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "crm_simulation" / "outputs"
TODAY = date(2026, 12, 20)  # Fixed reference date makes the output reproducible.
SEED = 43
RNG = random.Random(SEED)
FILES = [OUT / "crm_prospects_5000.csv", OUT / "crm_special_scenarios_500.csv"]
COLUMNS = ["activity_id", "lead_id", "scenario_type", "activity_date", "days_ago",
           "activity_type", "reaction", "source", "synthetic"]


def load_leads():
    leads = []
    for file in FILES:
        if not file.is_file():
            raise FileNotFoundError(f"Run generate_crm_prospects.py first: {file}")
        with file.open(newline="", encoding="utf-8-sig") as f:
            leads += list(csv.DictReader(f))
    ids = [p["lead_id"] for p in leads]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate lead IDs")
    return leads


def make_activity(lead, ago, number):
    action = RNG.choices(["Email", "Call", "Demo"], weights=[0.60, 0.32, 0.08])[0]
    interest = float(lead["interest_score"]) / 100
    fatigue = min(1.0, int(lead["contacts_last_7_days"]) / 7)
    p_positive = max(.05, min(.85, .12 + .5 * interest - .15 * fatigue))
    u = RNG.random()
    reaction = "positive" if u < p_positive else "negative" if u > .9 else "neutral"
    return {
        "activity_id": f"ACT-{number:07d}", "lead_id": lead["lead_id"],
        "scenario_type": lead.get("scenario_type", "standard"),
        "activity_date": (TODAY - timedelta(days=ago)).isoformat(),
        "days_ago": ago, "activity_type": action, "reaction": reaction,
        "source": "synthetic_illustrative_log_v1", "synthetic": "true"
    }


def generate(leads):
    activities = []
    for lead in leads:
        recent_count = int(lead["contacts_last_7_days"])
        days_since = int(lead["days_since_last_contact"])
        cycle = int(lead["sales_cycle_days"])
        if (recent_count == 0 and days_since < 7) or (recent_count > 0 and days_since > 6):
            raise ValueError(f"Inconsistent contact history for {lead['lead_id']}")
        ages = []
        if recent_count:
            ages = [days_since] + [RNG.randint(days_since, 6) for _ in range(recent_count - 1)]
        # Older history, consistent with last-contact age. A lead may have no past log.
        old_count = RNG.randint(1, 4)
        old_start = max(7, days_since)
        old_end = max(old_start, min(180, max(cycle, old_start)))
        ages += [RNG.randint(old_start, old_end) for _ in range(old_count)]
        # When no recent contacts, force the last-contact age to appear in the log.
        if recent_count == 0:
            ages[0] = days_since
        for ago in sorted(ages, reverse=True):
            activities.append(make_activity(lead, ago, len(activities) + 1))
    return activities


def validate(leads, events):
    by_lead = defaultdict(list)
    for event in events:
        by_lead[event["lead_id"]].append(int(event["days_ago"]))
    for lead in leads:
        ages = by_lead[lead["lead_id"]]
        expected_recent = int(lead["contacts_last_7_days"])
        expected_last = int(lead["days_since_last_contact"])
        assert sum(ago < 7 for ago in ages) == expected_recent, lead["lead_id"]
        assert min(ages) == expected_last, lead["lead_id"]


def main():
    RNG.seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    leads = load_leads()
    events = generate(leads)
    validate(leads, events)
    path = OUT / "crm_activities.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(events)
    report = {
        "seed": SEED, "reference_date": TODAY.isoformat(),
        "prospects": len(leads), "activities": len(events),
        "counts_by_type": dict(Counter(e["activity_type"] for e in events)),
        "validated_last_contact_and_last_7_days": True,
        "limitations": [
            "Activity type and reaction are heuristic simulations, not customer observations.",
            "Historical email opens/replies and answered-call counters are not reconstructed from this log.",
            "Do not use these synthetic reactions as observed labels or empirical RL validation."
        ]
    }
    (OUT / "activities_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== SMARTSALES CRM ACTIVITY SIMULATION ===")
    print("Prospects:", len(leads))
    print("Synthetic activities:", len(events))
    print("Validated recent contacts / last-contact age: YES")
    print("CSV:", path)
    print("Report:", OUT / "activities_report.json")


if __name__ == "__main__":
    main()
