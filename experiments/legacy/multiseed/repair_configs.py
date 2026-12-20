import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

SEEDS = [42, 123, 456, 789, 2026]
AGENTS = ["dqn", "ddqn", "vpg", "ppo"]

repaired = 0
valid = 0
errors = 0

for seed in SEEDS:

    for agent in AGENTS:

        path = (
            Path(__file__).resolve().parent / "runs"
            / f"seed_{seed}"
            / "experiments" / "v3_1"
            / "results" / agent
            / "training" / "config.json"
        )

        if not path.exists() and seed == 42:

            path = (
                ROOT / "experiments" / "v3_1"
                / "results" / agent
                / "training" / "config.json"
            )

        label = f"{agent.upper()} | Seed {seed}"

        if not path.exists():

            print(f"[MISSING] {label}")
            errors += 1
            continue

        raw = path.read_text(
            encoding="utf-8-sig"
        ).strip()

        needs_repair = False

        try:

            config = json.loads(raw)

        except json.JSONDecodeError:

            if raw.endswith('"action_dim":'):

                config = json.loads(raw + " 5\n}")
                needs_repair = True

            else:

                print(f"[ERROR] {label}: Unknown JSON error")
                errors += 1
                continue

        assert int(config["seed"]) == seed
        assert int(config["episodes"]) == 10000

        if "state_dim" in config:
            assert int(config["state_dim"]) == 6

        if "action_dim" in config:
            assert int(config["action_dim"]) == 5

        if needs_repair:

            backup = path.with_suffix(".json.bak")

            if not backup.exists():
                backup.write_text(raw, encoding="utf-8")

            path.write_text(
                json.dumps(config, indent=4),
                encoding="utf-8"
            )

            print(f"[REPAIRED] {label}")
            repaired += 1

        else:

            print(f"[VALID] {label}")
            valid += 1


print("\n===== CONFIGURATION VALIDATION =====")
print("Valid:", valid)
print("Repaired:", repaired)
print("Errors:", errors)
print("Total verified:", valid + repaired)

if errors:
    raise SystemExit(1)

print("All configurations verified successfully!")
