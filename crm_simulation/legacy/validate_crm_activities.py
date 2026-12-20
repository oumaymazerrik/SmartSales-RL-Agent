
import csv
import json
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "crm_simulation" / "outputs"

REFERENCE_DATE = date(2026, 12, 20)


def read_csv(filename):
    with (DATA / filename).open(
        encoding="utf-8-sig", newline=""
    ) as file:
        return list(csv.DictReader(file))


def main():
    standard = read_csv("crm_prospects_5000.csv")
    special = read_csv("crm_special_scenarios_500.csv")
    activities = read_csv("crm_activities.csv")

    prospects = {
        p["lead_id"]: p
        for p in standard + special
    }

    errors = []
    warnings = []
    counts = defaultdict(list)
    seen_ids = set()

    valid_types = {"Email", "Call", "Demo"}
    valid_reactions = {
        "positive", "neutral", "negative"
    }

    for a in activities:
        activity_id = a["activity_id"]
        lead_id = a["lead_id"]

        if activity_id in seen_ids:
            errors.append(
                f"Duplicate activity: {activity_id}"
            )
        seen_ids.add(activity_id)

        if lead_id not in prospects:
            errors.append(
                f"Unknown prospect: {lead_id}"
            )
            continue

        if a["activity_type"] not in valid_types:
            errors.append(
                f"Invalid activity type: {activity_id}"
            )

        if a["reaction"] not in valid_reactions:
            errors.append(
                f"Invalid reaction: {activity_id}"
            )

        try:
            activity_date = date.fromisoformat(
                a["activity_date"]
            )
            days_ago = int(a["days_ago"])

            if activity_date != (
                REFERENCE_DATE - timedelta(days=days_ago)
            ):
                errors.append(
                    f"Date mismatch: {activity_id}"
                )

            if days_ago < 0:
                errors.append(
                    f"Future activity: {activity_id}"
                )

            counts[lead_id].append(days_ago)

        except (ValueError, OverflowError):
            errors.append(
                f"Invalid date: {activity_id}"
            )

    mismatched_contacts = 0
    mismatched_last_contact = 0

    for lead_id, prospect in prospects.items():
        days = counts.get(lead_id, [])

        recent = sum(
            0 <= d <= 6 for d in days
        )

        expected_recent = int(
            prospect["contacts_last_7_days"]
        )

        if recent != expected_recent:
            mismatched_contacts += 1

        if days:
            actual_last = min(days)
            expected_last = int(
                prospect["days_since_last_contact"]
            )

            if actual_last != expected_last:
                mismatched_last_contact += 1

    report = {
        "prospects": len(prospects),
        "activities": len(activities),
        "unique_activity_ids": len(seen_ids),
        "activity_types": dict(Counter(
            a["activity_type"] for a in activities
        )),
        "structural_errors": len(errors),
        "recent_contact_mismatches": (
            mismatched_contacts
        ),
        "last_contact_mismatches": (
            mismatched_last_contact
        ),
        "error_examples": errors[:20],
        "note": (
            "Illustrative histories may not reconcile "
            "with CRM snapshot counters."
        )
    }

    output = DATA / "activities_validation_report.json"
    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n=== CRM ACTIVITIES VALIDATION ===")
    print("Prospects:", len(prospects))
    print("Activities:", len(activities))
    print("Structural errors:", len(errors))
    print(
        "Recent contact mismatches:",
        mismatched_contacts
    )
    print(
        "Last contact mismatches:",
        mismatched_last_contact
    )
    print("Report:", output)

    if errors:
        print("\nSTRUCTURAL VALIDATION FAILED")
    else:
        print("\nSTRUCTURAL VALIDATION PASSED")

    if mismatched_contacts or mismatched_last_contact:
        print(
            "WARNING: CRM histories do not fully "
            "match CRM snapshot fields."
        )


if __name__ == "__main__":
    main()
