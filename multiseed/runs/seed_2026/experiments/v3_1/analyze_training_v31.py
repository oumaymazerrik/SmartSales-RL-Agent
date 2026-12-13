import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

RESULTS_DIR = (
    Path(__file__).resolve().parent
    / "results"
    / "dqn"
    / "training"
)

BASELINE_DIR = (
    Path(__file__).resolve().parent
    / "results"
    / "baseline"
)

ACTIONS = [
    "Email",
    "Call",
    "Demo",
    "Wait",
    "Disqualify"
]

OUTCOMES = [
    "conversion",
    "churn",
    "timeout",
    "qualified_disqualification",
    "unjustified_disqualification"
]


# ==========================================
# LOAD EXISTING RESULTS
# ==========================================

df = pd.read_csv(
    RESULTS_DIR / "training_history.csv"
)

trajectories = pd.read_csv(
    RESULTS_DIR / "trajectories.csv"
)

baseline = pd.read_csv(
    BASELINE_DIR / "metrics.csv"
).iloc[0]

df = df.sort_values("episode")

EPISODES = len(df)

print("Training episodes found:", EPISODES)

if EPISODES != 10000:
    print("WARNING: Expected 10000 episodes.")

print("Transitions found:", len(trajectories))

print("\nAvailable columns:")
print(df.columns.tolist())


# ==========================================
# METRICS
# ==========================================

eligible = df[df["initial_budget"] >= 0.30]

last100 = df.tail(100)
last1000 = df.tail(1000)

outcome_counts = df["outcome"].value_counts()
action_counts = trajectories["action"].value_counts()

metrics = {
    "Agent": "DQN",
    "Episodes": int(EPISODES),

    "Average Reward": float(
        df["total_reward"].mean()
    ),

    "Reward Std": float(
        df["total_reward"].std()
    ),

    "Maximum Reward": float(
        df["total_reward"].max()
    ),

    "Minimum Reward": float(
        df["total_reward"].min()
    ),

    "Conversion Rate": float(
        df["conversion"].mean() * 100
    ),

    "Eligible Conversion Rate": float(
        eligible["conversion"].mean() * 100
        if not eligible.empty else 0.0
    ),

    "Churn Rate": float(
        df["churn"].mean() * 100
    ),

    "Timeout Rate": float(
        outcome_counts.get("timeout", 0)
        / EPISODES * 100
    ),

    "Qualified Disqualification": float(
        outcome_counts.get(
            "qualified_disqualification", 0
        ) / EPISODES * 100
    ),

    "Unjustified Disqualification": float(
        outcome_counts.get(
            "unjustified_disqualification", 0
        ) / EPISODES * 100
    ),

    "Average Steps": float(
        df["steps"].mean()
    ),

    "Final 100 Average Reward": float(
        last100["total_reward"].mean()
    ),

    "Final 100 Conversion Rate": float(
        last100["conversion"].mean() * 100
    ),

    "Final 1000 Average Reward": float(
        last1000["total_reward"].mean()
    ),

    "Final 1000 Conversion Rate": float(
        last1000["conversion"].mean() * 100
    ),

    "Final Epsilon": float(
        df["epsilon"].iloc[-1]
    )
}


# ==========================================
# SAVE METRICS
# ==========================================

with open(
    RESULTS_DIR / "training_metrics.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(metrics, file, indent=4)

pd.DataFrame([metrics]).to_csv(
    RESULTS_DIR / "training_metrics.csv",
    index=False
)


# ==========================================
# PRINT SUMMARY
# ==========================================

print("\n===== DQN V3.1 TRAINING SUMMARY =====")

for key, value in metrics.items():

    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")


print("\n===== OUTCOME DISTRIBUTION =====")

for outcome in OUTCOMES:

    count = outcome_counts.get(outcome, 0)

    print(
        f"{outcome}: {count} "
        f"({count / EPISODES:.2%})"
    )


print("\n===== ACTION DISTRIBUTION =====")

total_actions = len(trajectories)

for action in ACTIONS:

    count = action_counts.get(action, 0)

    print(
        f"{action}: {count} "
        f"({count / total_actions:.2%})"
    )


# ==========================================
# PLOT 1: TRAINING REWARDS
# ==========================================

plt.figure(figsize=(13, 5))

plt.plot(
    df["episode"],
    df["total_reward"],
    alpha=0.15,
    label="Episode Reward"
)

plt.plot(
    df["episode"],
    df["total_reward"].rolling(100).mean(),
    label="Moving Average (100)",
    linewidth=2
)

plt.axhline(
    baseline["Average Reward"],
    linestyle="--",
    label="Rule-Based Evaluation Reference"
)

plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("SmartSales - DQN V3.1 Training Rewards")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "training_rewards.png",
    dpi=150
)

plt.close()


# ==========================================
# PLOT 2: CONVERSION RATE
# ==========================================

plt.figure(figsize=(13, 5))

plt.plot(
    df["episode"],
    df["conversion"].rolling(100).mean() * 100,
    label="Moving Average (100)"
)

plt.axhline(
    baseline["Conversion Rate"],
    linestyle="--",
    label="Rule-Based Evaluation Reference"
)

plt.xlabel("Episode")
plt.ylabel("Conversion Rate (%)")
plt.title("DQN V3.1 - Conversion Rate")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "conversion_rate.png",
    dpi=150
)

plt.close()


# ==========================================
# PLOT 3: TRAINING LOSS
# ==========================================

plt.figure(figsize=(13, 5))

plt.plot(
    df["episode"],
    df["average_loss"].rolling(100).mean()
)

plt.xlabel("Episode")
plt.ylabel("Huber Loss")
plt.title("DQN V3.1 - Training Loss")
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "training_loss.png",
    dpi=150
)

plt.close()


# ==========================================
# PLOT 4: EPSILON DECAY
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(
    df["episode"],
    df["epsilon"]
)

plt.xlabel("Episode")
plt.ylabel("Epsilon")
plt.title("DQN V3.1 - Exploration Decay")
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "epsilon_decay.png",
    dpi=150
)

plt.close()


# ==========================================
# PLOT 5: ACTION DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 5))

percentages = [
    action_counts.get(action, 0)
    / total_actions * 100
    for action in ACTIONS
]

bars = plt.bar(ACTIONS, percentages)

plt.bar_label(bars, fmt="%.2f%%")

plt.ylabel("Frequency (%)")
plt.title("DQN V3.1 - Training Action Distribution")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "action_distribution.png",
    dpi=150
)

plt.close()


# ==========================================
# PLOT 6: OUTCOME DISTRIBUTION
# ==========================================

plt.figure(figsize=(12, 6))

percentages = [
    outcome_counts.get(outcome, 0)
    / EPISODES * 100
    for outcome in OUTCOMES
]

bars = plt.bar(OUTCOMES, percentages)

plt.bar_label(bars, fmt="%.2f%%")

plt.xticks(rotation=20, ha="right")
plt.ylabel("Percentage (%)")
plt.title("DQN V3.1 - Training Outcome Distribution")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "outcome_distribution.png",
    dpi=150
)

plt.close()


# ==========================================
# PLOT 7: ACTION EVOLUTION
# ==========================================

trajectories["episode_block"] = (
    (trajectories["episode"] - 1) // 500
) * 500 + 1

action_evolution = pd.crosstab(
    trajectories["episode_block"],
    trajectories["action"],
    normalize="index"
) * 100

action_evolution = action_evolution.reindex(
    columns=ACTIONS,
    fill_value=0
)

action_evolution.to_csv(
    RESULTS_DIR / "action_evolution.csv"
)

plt.figure(figsize=(13, 6))

for action in ACTIONS:

    plt.plot(
        action_evolution.index,
        action_evolution[action],
        label=action
    )

plt.xlabel("Episode block (500 episodes)")
plt.ylabel("Action Frequency (%)")
plt.title("DQN V3.1 - Evolution of Action Selection")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "action_evolution.png",
    dpi=150
)

plt.close()


print("\nAnalysis completed successfully!")
print("No retraining was performed.")
print("Results saved in:", RESULTS_DIR)
