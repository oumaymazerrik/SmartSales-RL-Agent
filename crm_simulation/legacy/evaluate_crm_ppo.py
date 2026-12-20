"""Evaluate SmartSales PPO recommendations on synthetic CRM records.

Run from SmartSales-RL-Agent project root, with FastAPI already running:
    python -m crm_simulation.legacy.evaluate_crm_ppo --limit 20
    python -m crm_simulation.legacy.evaluate_crm_ppo

Uses POST /predict/crm without altering the agent or CRM records.
This is decision-level stress testing, NOT an observed conversion-rate estimate.
"""

import argparse
import csv
import json
import math
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "crm_simulation" / "outputs"
CRM_FIELDS = (
    "lead_id", "emails_opened", "emails_replied", "calls_answered",
    "interest_score", "available_budget", "product_price",
    "readiness_score", "contacts_last_7_days", "days_since_last_contact",
    "days_remaining", "sales_cycle_days",
)
INTEGER_FIELDS = {
    "emails_opened", "emails_replied", "calls_answered", "contacts_last_7_days",
    "days_since_last_contact", "days_remaining", "sales_cycle_days",
}
FLOAT_FIELDS = {"interest_score", "available_budget", "product_price", "readiness_score"}
ACTIONS = ("Email", "Call", "Demo", "Wait", "Disqualify")


def load_rows():
    standard_file = DATA / "crm_prospects_5000.csv"
    special_file = DATA / "crm_special_scenarios_500.csv"
    for path in (standard_file, special_file):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; generate prospects first.")
    records = []
    for path, dataset in ((standard_file, "standard"), (special_file, "special")):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for line, row in enumerate(csv.DictReader(stream), start=2):
                try:
                    crm = {"lead_id": row["lead_id"]}
                    crm.update({k: int(row[k]) for k in INTEGER_FIELDS})
                    crm.update({k: float(row[k]) for k in FLOAT_FIELDS})
                    if not all(math.isfinite(crm[k]) for k in FLOAT_FIELDS):
                        raise ValueError("non-finite numeric CRM field")
                    records.append({
                        "crm": {k: crm[k] for k in CRM_FIELDS},
                        "dataset": dataset,
                        "scenario_type": row.get("scenario_type") or "standard",
                    })
                except (ValueError, KeyError) as exc:
                    raise ValueError(f"Invalid CRM row in {path.name}:{line}: {exc}") from exc
    if len({r["crm"]["lead_id"] for r in records}) != len(records):
        raise ValueError("Duplicate lead_id in combined dataset")
    return records


def request_json(url, payload=None, timeout=15):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    request = Request(url, data=body, headers=headers, method="GET" if body is None else "POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            data = response.read().decode("utf-8")
            return json.loads(data)
    except HTTPError as exc:
        detail = exc.read(500).decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"Connection failed: {exc}") from exc


def extract_prediction(payload):
    """Read the actual /predict/crm response: {lead_id, normalized_state, recommendation: {...}}."""
    if not isinstance(payload, dict):
        raise ValueError("API returned a non-object JSON response")
    prediction = payload.get("recommendation")
    if not isinstance(prediction, dict):
        raise ValueError("Missing or invalid 'recommendation' object in /predict/crm response")
    action = prediction.get("recommended_action")
    if action not in ACTIONS:
        raise ValueError(f"Unexpected recommended_action: {action!r}")
    probabilities = prediction.get("action_probabilities")
    if not isinstance(probabilities, dict):
        raise ValueError("recommendation.action_probabilities must be a dictionary")
    if set(probabilities) != set(ACTIONS):
        raise ValueError(f"Unexpected action_probabilities keys: {list(probabilities)}")
    probabilities = {key: float(probabilities[key]) for key in ACTIONS}
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in probabilities.values()):
        raise ValueError("Invalid action probability")
    if abs(sum(probabilities.values()) - 1.0) > 0.01:
        raise ValueError("Action probabilities do not sum to one")
    confidence = float(prediction["selected_probability"])
    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("Invalid selected_probability")
    if abs(confidence - probabilities[action]) > 0.01:
        raise ValueError("Selected probability does not match recommended action")
    return action, confidence, probabilities


def business_alerts(crm, action):
    """Exploratory QA flags, NOT ground-truth labels or policy constraints."""
    flags = []
    budget_ratio = min(1.0, crm["available_budget"] / crm["product_price"])
    contact_pressure = min(1.0, crm["contacts_last_7_days"] / 7.0)
    recovery = min(1.0, crm["days_since_last_contact"] / 7.0)
    fatigue = contact_pressure * (1 - recovery)
    readiness = crm["readiness_score"] / 100.0
    interest = crm["interest_score"] / 100.0
    remaining = crm["days_remaining"] / crm["sales_cycle_days"]

    if action == "Disqualify" and budget_ratio >= 0.30:
        flags.append("disqualify_with_budget_at_least_0_30")
    if action in {"Email", "Call", "Demo"} and fatigue >= 0.80:
        flags.append("outreach_with_high_fatigue")
    if action == "Disqualify" and budget_ratio >= 0.80 and readiness >= 0.80:
        flags.append("disqualify_high_budget_and_readiness")
    if action == "Wait" and readiness >= 0.90 and budget_ratio >= 0.80 and remaining <= 0.10:
        flags.append("wait_with_ready_urgent_prospect")
    if action == "Demo" and budget_ratio < 0.30:
        flags.append("demo_with_insufficient_budget")
    if action == "Disqualify" and interest >= 0.80 and budget_ratio < 0.30:
        flags.append("budget_constrained_interested_prospect_review")
    return flags


def evaluate_one(index, record, url, timeout, retries):
    crm = record["crm"]
    last_error = None
    for attempt in range(retries + 1):
        try:
            payload = request_json(url, crm, timeout)
            action, confidence, probabilities = extract_prediction(payload)
            alerts = business_alerts(crm, action)
            return index, {
                "lead_id": crm["lead_id"],
                "dataset": record["dataset"],
                "scenario_type": record["scenario_type"],
                "recommended_action": action,
                "selected_probability": "" if confidence is None else round(confidence, 6),
                "action_probabilities_json": json.dumps(probabilities, ensure_ascii=False, sort_keys=True),
                "alert_count": len(alerts),
                "alerts": ";".join(alerts),
                "status": "ok",
                "error": "",
            }
        except (RuntimeError, ValueError, TypeError, KeyError) as exc:
            last_error = str(exc)
            if attempt < retries:
                time.sleep(0.2 * (attempt + 1))
    return index, {
        "lead_id": crm["lead_id"], "dataset": record["dataset"],
        "scenario_type": record["scenario_type"],
        "recommended_action": "", "selected_probability": "",
        "action_probabilities_json": "", "alert_count": 0, "alerts": "",
        "status": "error", "error": last_error,
    }


def write_csv(path, records, cols):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=cols)
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description="Evaluate PPO on synthetic CRM snapshots")
    parser.add_argument("--url", default="http://127.0.0.1:8001", help="FastAPI base URL")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate the first N records (quick test)")
    parser.add_argument("--workers", type=int, default=6, help="Parallel requests (default: 6)")
    parser.add_argument("--timeout", type=float, default=15, help="Timeout per request in seconds")
    parser.add_argument("--retries", type=int, default=1, help="Retry failures, default 1")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.workers <= 0 or args.timeout <= 0 or args.retries < 0:
        parser.error("--workers/--timeout must be positive and --retries non-negative")

    rows = load_rows()
    if args.limit is not None:
        rows = rows[:args.limit]
    base = args.url.rstrip("/")
    print("Checking FastAPI:", base)
    try:
        health = request_json(base + "/health", timeout=args.timeout)
        print("API health:", health)
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(
            f"FastAPI unavailable: {exc}\nStart it in a second terminal:\n"
            "python -m uvicorn deployment.api.main:app --reload --port 8001"
        ) from exc

    api_url = base + "/predict/crm"
    print(f"Evaluating {len(rows)} synthetic CRM records via POST {api_url}...")
    results = [None] * len(rows)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(evaluate_one, i, row, api_url, args.timeout, args.retries)
                 for i, row in enumerate(rows)]
        for n, future in enumerate(as_completed(tasks), 1):
            index, result = future.result()
            results[index] = result
            if n % 500 == 0 or n == len(rows):
                print(f"  processed {n}/{len(rows)}")

    valid = [r for r in results if r["status"] == "ok"]
    failures = [r for r in results if r["status"] != "ok"]
    action_counts = Counter(r["recommended_action"] for r in valid)
    alert_counts = Counter(flag for r in valid for flag in r["alerts"].split(";") if flag)
    groups = defaultdict(list)
    for r in valid:
        groups[r["scenario_type"]].append(r)
    group_rows = []
    for scenario, subset in sorted(groups.items()):
        item = {"scenario_type": scenario, "n": len(subset),
                "alerted_records": sum(r["alert_count"] > 0 for r in subset)}
        for action in ACTIONS:
            item[action] = sum(r["recommended_action"] == action for r in subset)
        group_rows.append(item)

    DATA.mkdir(parents=True, exist_ok=True)
    suffix = "_sample" if args.limit is not None else ""
    predictions_path = DATA / f"ppo_crm_predictions{suffix}.csv"
    groups_path = DATA / f"ppo_scenario_summary{suffix}.csv"
    report_path = DATA / f"ppo_crm_evaluation_report{suffix}.json"
    write_csv(predictions_path, results, list(results[0].keys()))
    write_csv(groups_path, group_rows, ["scenario_type", "n", "alerted_records", *ACTIONS])
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_provenance": "synthetic CRM snapshots; illustrative interaction logs not used to determine rewards",
        "api_endpoint": api_url,
        "evaluated": len(rows),
        "successful": len(valid),
        "failed": len(failures),
        "action_distribution": dict(action_counts),
        "alert_counts": dict(alert_counts),
        "records_with_alerts": sum(r["alert_count"] > 0 for r in valid),
        "errors_sample": failures[:10],
        "interpretation": (
            "Exploratory decision-level QA. Alerts are heuristic review triggers, "
            "not proof of incorrect decisions. No conversion/churn outcomes or policy "
            "effectiveness are estimated from these one-step predictions."
        ),
        "files": [str(predictions_path), str(groups_path)],
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SMARTSALES PPO CRM EVALUATION ===")
    print("Total:", len(rows), "Success:", len(valid), "Errors:", len(failures))
    print("Actions:", dict(action_counts))
    print("Records needing review:", report["records_with_alerts"])
    print("Alerts:", dict(alert_counts))
    print("Predictions:", predictions_path)
    print("By scenario:", groups_path)
    print("Report:", report_path)
    if failures:
        raise SystemExit("Some API predictions failed; inspect report before interpreting results.")


if __name__ == "__main__":
    main()
