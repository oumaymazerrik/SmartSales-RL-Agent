
"""Read-only audit of SmartSales-RL-Agent for CRM simulator design.
Run at repository root: python -m crm_simulation.legacy.audit_rl_environment
No model training, no source changes, no dependency installs.
"""

from pathlib import Path
import ast
import csv
import json

ROOT = Path.cwd()
OUT = ROOT / "crm_simulation" / "audit"
OUT.mkdir(parents=True, exist_ok=True)

STATE = (
    "engagement",
    "interest",
    "budget",
    "readiness",
    "fatigue",
    "remaining_time",
)

EXCLUDE = {
    ".git", ".venv", "venv", "node_modules",
    "__pycache__", "htmlcov", ".pytest_cache", "paper_results"
}


def allowed(p):
    return not (set(p.relative_to(ROOT).parts) & EXCLUDE)


def candidates(suffix):
    return sorted(
        p for p in ROOT.rglob("*" + suffix)
        if p.is_file() and allowed(p)
    )


def fmtpath(p):
    return str(p.relative_to(ROOT)).replace("\\", "/")


report = [
    "# RL environment audit — SmartSales-RL-Agent",
    "",
    "Read-only repository inspection (no training).",
    "",
]

# 1. Verify State Builder
state_builder = ROOT / "deployment/api/state_builder.py"

if state_builder.exists():
    content = state_builder.read_text(encoding="utf-8-sig")
    report += [
        "## State builder",
        f"- File: `{fmtpath(state_builder)}`",
        f"- Six state variables: {', '.join(STATE)}",
        f"- CRMProspect present: {'class CRMProspect' in content}",
        "",
    ]
else:
    report += [
        "## State builder",
        "- MISSING: deployment/api/state_builder.py",
        "",
    ]

# 2. Identify relevant Python files
report += ["## Relevant source files", ""]

keywords = (
    "environment", "env", "reward",
    "simulat", "state", "train", "ppo", "crm"
)

found = []

for p in candidates(".py"):
    rel = fmtpath(p).lower()
    if any(k in rel for k in keywords):
        found.append(p)

for p in found[:100]:
    report.append(f"- `{fmtpath(p)}`")

report.append("")

# 3. Identify RL functions and classes
report += [
    "## Candidate RL environment and reward definitions",
    "",
]

for p in found:
    if len(p.relative_to(ROOT).parts) > 7:
        continue

    try:
        source = p.read_text(encoding="utf-8-sig")
        tree = ast.parse(source)
    except (UnicodeError, SyntaxError, OSError):
        continue

    definitions = []

    for node in ast.walk(tree):
        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            name = node.name

            if any(
                k in name.lower()
                for k in (
                    "reward", "reset", "step",
                    "environment", "simulate",
                    "state", "transition",
                    "observation", "prospect"
                )
            ):
                definitions.append((name, node.lineno))

    if definitions:
        report.append(
            f"**`{fmtpath(p)}`**: "
            + ", ".join(
                f"`{name}` (line {line})"
                for name, line in definitions[:20]
            )
        )

report.append("")

# 4. Inspect training configurations
report += ["## Training configuration files", ""]

configs = [
    p for p in candidates(".json")
    if p.name == "config.json"
    and (
        "training" in fmtpath(p)
        or "runs/" in fmtpath(p)
    )
]

for p in configs[:8]:
    try:
        obj = json.loads(
            p.read_text(encoding="utf-8-sig")
        )

        if isinstance(obj, dict):
            keys = ", ".join(list(obj.keys())[:18])
            report.append(f"- `{fmtpath(p)}`: {keys}")
        else:
            report.append(f"- `{fmtpath(p)}` (non-object)")

    except (json.JSONDecodeError, UnicodeError, OSError):
        report.append(f"- `{fmtpath(p)}` (unreadable JSON)")

report.append("")

# 5. Identify state columns in CSVs
report += ["## CSVs with relevant state fields", ""]

selected = []

for p in candidates(".csv"):
    if not any(
        k in fmtpath(p).lower()
        for k in (
            "training", "trajector",
            "episodes", "per_seed", "evaluation"
        )
    ):
        continue

    try:
        with p.open(
            "r", encoding="utf-8-sig", newline=""
        ) as f:
            headers = next(csv.reader(f), [])
    except (OSError, UnicodeError, csv.Error):
        continue

    matches = [
        h for h in headers
        if any(s in h.lower() for s in STATE)
    ]

    if matches:
        selected.append((p, headers, matches))

for p, headers, matches in selected[:25]:
    report.append(
        f"- `{fmtpath(p)}`: "
        + ", ".join(f"`{m}`" for m in matches)
    )

if not selected:
    report.append(
        "- No explicit state columns found."
    )

report.append("")

# 6. Calculate observed state distributions
stats = []

for p, headers, matches in selected[:10]:
    values = {s: [] for s in STATE}

    try:
        with p.open(
            "r", encoding="utf-8-sig", newline=""
        ) as f:
            reader = csv.DictReader(f)

            for i, row in enumerate(reader):
                if i >= 200000:
                    break

                for s in STATE:
                    keys = [
                        h for h in matches
                        if h.lower() == s
                        or h.lower().endswith("_" + s)
                    ]

                    if not keys:
                        continue

                    try:
                        x = float(row[keys[0]])

                        if x == x and abs(x) != float("inf"):
                            values[s].append(x)

                    except (TypeError, ValueError):
                        pass

    except (OSError, UnicodeError, csv.Error):
        continue

    for s, arr in values.items():
        if not arr:
            continue

        a = sorted(arr)

        def quant(q):
            return round(a[int((len(a) - 1) * q)], 4)

        stats.append({
            "source": fmtpath(p),
            "variable": s,
            "n": len(a),
            "min": round(a[0], 4),
            "p05": quant(0.05),
            "median": quant(0.50),
            "p95": quant(0.95),
            "max": round(a[-1], 4),
            "mean": round(sum(a) / len(a), 4),
        })

if stats:
    output_csv = OUT / "training_state_distributions.csv"

    with output_csv.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(stats[0])
        )
        writer.writeheader()
        writer.writerows(stats)

    report += [
        "## Observed training-state distributions",
        f"- Exported {len(stats)} statistics.",
        "- These describe saved CSVs, not necessarily all training states.",
        "",
    ]
else:
    report += [
        "## Observed training-state distributions",
        "- State distributions could not be automatically recovered.",
        "- Inspect environment source and trajectory serialization.",
        "",
    ]

# 7. Final audit recommendations
report += [
    "## Required checks before simulation",
    "",
    "- Match the PPO training state space.",
    "- Preserve the six state variables and their order.",
    "- Preserve StateBuilder v1.0 formulas.",
    "- Avoid data leakage from final Won/Lost outcomes.",
    "- Clearly label synthetic CRM records.",
    "- Compare simulated states with training distributions.",
    "- Create independent stress-test scenarios.",
    "",
]

report_path = OUT / "environment_audit.md"
report_path.write_text(
    "\n".join(report) + "\n",
    encoding="utf-8"
)

print("\n=== SMARTSALES RL ENVIRONMENT AUDIT ===")
print("Audit created:", report_path)
print("Relevant Python files:", len(found))
print("Relevant CSV files:", len(selected))
print("Recovered state statistics:", len(stats))

print("\nPotential environment files:")
for p in found[:12]:
    print(" -", fmtpath(p))

print("\nAudit completed.")
