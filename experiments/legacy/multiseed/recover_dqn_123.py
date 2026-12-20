import json
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from experiments.v3_1.dqn_v31 import DQN

root = Path(__file__).resolve().parent / "runs/seed_123/experiments/v3_1/results/dqn/training"

history = pd.read_csv(root / "training_history.csv")
trajectories = pd.read_csv(root / "trajectories.csv")

# Verify training completeness

assert len(history) == 10000
assert history["episode"].nunique() == 10000
assert history["episode"].max() == 10000
assert len(trajectories) == history["steps"].sum()

model = DQN(6, 5)

model.load_state_dict(
    torch.load(
        root / "dqn_v31_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

print("Model verified successfully!")
print("Training episodes:", len(history))
print("Transitions:", len(trajectories))

print("\nOriginal partial configuration:")
print((root / "config.json").read_text(encoding="utf-8-sig"))

print("\nTraining history columns:")
print(history.columns.tolist())

print("\nTrajectory columns:")
print(trajectories.columns.tolist())

eligible = history[history["initial_budget"] >= 0.30]

metrics = {
    "Agent": "DQN",
    "Seed": 123,
    "Episodes": int(len(history)),
    "Collected Transitions": int(len(trajectories)),
    "Average Reward": float(history["total_reward"].mean()),
    "Reward Std": float(history["total_reward"].std()),
    "Maximum Reward": float(history["total_reward"].max()),
    "Minimum Reward": float(history["total_reward"].min()),
    "Conversion Rate": float(history["conversion"].mean() * 100),
    "Eligible Conversion Rate": float(
        eligible["conversion"].mean() * 100
    ),
    "Churn Rate": float(history["churn"].mean() * 100),
    "Timeout Rate": float(
        (history["outcome"] == "timeout").mean() * 100
    ),
    "Qualified Disqualification": float(
        (history["outcome"] == "qualified_disqualification").mean() * 100
    ),
    "Unjustified Disqualification": float(
        (history["outcome"] == "unjustified_disqualification").mean() * 100
    ),
    "Average Steps": float(history["steps"].mean()),
    "Final 100 Average Reward": float(
        history.tail(100)["total_reward"].mean()
    ),
    "Final 100 Conversion Rate": float(
        history.tail(100)["conversion"].mean() * 100
    ),
    "Final 1000 Average Reward": float(
        history.tail(1000)["total_reward"].mean()
    ),
    "Final 1000 Conversion Rate": float(
        history.tail(1000)["conversion"].mean() * 100
    )
}

with open(root / "training_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

pd.DataFrame([metrics]).to_csv(
    root / "training_metrics.csv",
    index=False
)

print("\n===== RECOVERED DQN SEED 123 =====")

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nTraining metrics recovered successfully!")
