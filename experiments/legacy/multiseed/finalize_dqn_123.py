import json
from pathlib import Path
import pandas as pd
import torch

from experiments.v3_1.dqn_v31 import DQN

root = Path(__file__).resolve().parent / "runs/seed_123/experiments/v3_1/results/dqn/training"

# Recover configuration

config_path = root / "config.json"

raw = config_path.read_text(
    encoding="utf-8-sig"
).strip()

if raw.endswith('"action_dim":'):
    config = json.loads(raw + " 5\n}")
else:
    config = json.loads(raw)

assert config["seed"] == 123
assert config["episodes"] == 10000
assert config["state_dim"] == 6
assert config["action_dim"] == 5

config_path.write_text(
    json.dumps(config, indent=4),
    encoding="utf-8"
)

# Final integrity verification

history = pd.read_csv(
    root / "training_history.csv"
)

trajectories = pd.read_csv(
    root / "trajectories.csv"
)

assert len(history) == 10000
assert history["episode"].nunique() == 10000
assert len(trajectories) == history["steps"].sum()

model = DQN(6, 5)

model.load_state_dict(
    torch.load(
        root / "dqn_v31_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

assert all(
    torch.isfinite(p).all().item()
    for p in model.parameters()
)

with open(root / "training_metrics.json") as f:
    metrics = json.load(f)

assert metrics["Episodes"] == 10000
assert metrics["Seed"] == 123
assert metrics["Collected Transitions"] == len(trajectories)

# Mark recovered training as completed

success = {
    "agent": "dqn",
    "seed": 123,
    "episodes": 10000,
    "status": "completed",
    "recovered": True,
    "model": "dqn_v31_model.pth",
    "reason": "JSON serialization error repaired"
}

(root / "_SUCCESS.json").write_text(
    json.dumps(success, indent=4),
    encoding="utf-8"
)

print("Configuration repaired!")
print("Model integrity verified!")
print("DQN seed 123 officially recovered!")
print("No retraining required.")
