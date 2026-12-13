import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from pathlib import Path
from collections import Counter

from experiments.v3_1.sales_env_v31 import SalesEnvV31
from experiments.v3_1.dqn_v31 import DQN


# ==========================================
# CONFIGURATION
# ==========================================

EPISODES = 1000
SEED = 10000

ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    ROOT / "results" / "dqn" / "training"
    / "dqn_v31_model.pth"
)

BASELINE_DIR = ROOT / "results" / "baseline"

RESULTS_DIR = (
    ROOT / "results" / "dqn" / "evaluation"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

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

STATE_NAMES = [
    "engagement",
    "interest",
    "budget",
    "readiness",
    "fatigue",
    "remaining_time"
]


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

torch.set_num_threads(1)

env = SalesEnvV31()

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

model = DQN(state_dim, action_dim)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

model.requires_grad_(False)

print("DQN V3.1 model loaded successfully!")
print("Starting independent evaluation...")


# ==========================================
# GREEDY ACTION SELECTION
# ==========================================

def select_action(state):

    with torch.no_grad():

        state_tensor = torch.tensor(
            state,
            dtype=torch.float32
        )

        q_values = model(state_tensor)

        action = q_values.argmax().item()

    return action, q_values.numpy()


# ==========================================
# EVALUATION
# ==========================================

episode_logs = []
trajectory_logs = []

action_counts = Counter()
outcome_counts = Counter()

for episode in range(EPISODES):

    state, _ = env.reset(
        seed=SEED + episode
    )

    initial_state = state.copy()

    done = False
    total_reward = 0.0
    steps = 0

    while not done:

        # Greedy policy: epsilon = 0

        action, q_values = select_action(state)

        next_state, reward, terminated, truncated, info = (
            env.step(action)
        )

        done = terminated or truncated

        steps += 1
        total_reward += reward

        action_counts[info["action"]] += 1

        transition = {

            "episode": episode + 1,
            "seed": SEED + episode,
            "step": steps,

            "action": info["action"],
            "reaction": info["reaction"],

            "reward": reward,
            "outcome": info["outcome"],

            "selected_q_value": float(q_values[action])

        }

        # Save current and next states

        for i, name in enumerate(STATE_NAMES):

            transition[name] = float(state[i])

            transition[f"next_{name}"] = float(
                next_state[i]
            )

        # Save all predicted Q-values

        for i, action_name in enumerate(ACTIONS):

            transition[f"q_{action_name}"] = float(
                q_values[i]
            )

        trajectory_logs.append(transition)

        state = next_state

    # End of episode

    outcome = info["outcome"]

    outcome_counts[outcome] += 1

    episode_logs.append({

        "episode": episode + 1,
        "seed": SEED + episode,

        "total_reward": total_reward,
        "steps": steps,

        "conversion": int(info["conversion"]),
        "churn": int(info["churn"]),
        "outcome": outcome,

        "initial_engagement": float(initial_state[0]),
        "initial_interest": float(initial_state[1]),
        "initial_budget": float(initial_state[2]),
        "initial_readiness": float(initial_state[3]),
        "initial_fatigue": float(initial_state[4])

    })

    if (episode + 1) % 100 == 0:

        print(
            f"Evaluation: {episode + 1}/{EPISODES}"
        )

env.close()


# ==========================================
# SAVE EVALUATION DATA
# ==========================================

episodes_df = pd.DataFrame(episode_logs)

trajectories_df = pd.DataFrame(trajectory_logs)

episodes_df.to_csv(
    RESULTS_DIR / "episodes.csv",
    index=False
)

trajectories_df.to_csv(
    RESULTS_DIR / "trajectories.csv",
    index=False
)


# ==========================================
# ELIGIBLE PROSPECTS
# ==========================================

eligible = episodes_df[
    episodes_df["initial_budget"] >= 0.30
]

eligible_conversion_rate = (
    eligible["conversion"].mean() * 100
    if not eligible.empty else 0.0
)


# ==========================================
# EVALUATION METRICS
# ==========================================

metrics = {

    "Agent": "DQN",

    "Episodes": EPISODES,

    "Average Reward": float(
        episodes_df["total_reward"].mean()
    ),

    "Reward Std": float(
        episodes_df["total_reward"].std()
    ),

    "Maximum Reward": float(
        episodes_df["total_reward"].max()
    ),

    "Minimum Reward": float(
        episodes_df["total_reward"].min()
    ),

    "Conversion Rate": float(
        episodes_df["conversion"].mean() * 100
    ),

    "Eligible Conversion Rate": float(
        eligible_conversion_rate
    ),

    "Churn Rate": float(
        episodes_df["churn"].mean() * 100
    ),

    "Timeout Rate": (
        outcome_counts["timeout"]
        / EPISODES * 100
    ),

    "Qualified Disqualification": (
        outcome_counts["qualified_disqualification"]
        / EPISODES * 100
    ),

    "Unjustified Disqualification": (
        outcome_counts["unjustified_disqualification"]
        / EPISODES * 100
    ),

    "Average Steps": float(
        episodes_df["steps"].mean()
    )
}

pd.DataFrame([metrics]).to_csv(
    RESULTS_DIR / "metrics.csv",
    index=False
)

with open(
    RESULTS_DIR / "metrics.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(metrics, file, indent=4)


# ==========================================
# PRINT EVALUATION RESULTS
# ==========================================

print("\n===== DQN V3.1 EVALUATION =====")

for key, value in metrics.items():

    if isinstance(value, float):
        print(f"{key}: {value:.2f}")
    else:
        print(f"{key}: {value}")


print("\n===== OUTCOME DISTRIBUTION =====")

for outcome in OUTCOMES:

    count = outcome_counts[outcome]

    print(
        f"{outcome}: {count} "
        f"({count / EPISODES:.2%})"
    )


print("\n===== ACTION DISTRIBUTION =====")

total_actions = sum(action_counts.values())

for action in ACTIONS:

    count = action_counts[action]

    print(
        f"{action}: {count} "
        f"({count / total_actions:.2%})"
    )


# ==========================================
# LOAD RULE-BASED BASELINE
# ==========================================

baseline_metrics = pd.read_csv(
    BASELINE_DIR / "metrics.csv"
).iloc[0]

baseline_episodes = pd.read_csv(
    BASELINE_DIR / "episodes.csv"
)

baseline_trajectories = pd.read_csv(
    BASELINE_DIR / "trajectories.csv"
)


# ==========================================
# VERIFY SAME INITIAL PROFILES
# ==========================================

initial_columns = [
    "initial_engagement",
    "initial_interest",
    "initial_budget",
    "initial_readiness",
    "initial_fatigue"
]

base_sorted = baseline_episodes.sort_values("seed")
dqn_sorted = episodes_df.sort_values("seed")

same_seeds = np.array_equal(
    base_sorted["seed"].to_numpy(),
    dqn_sorted["seed"].to_numpy()
)

same_profiles = same_seeds and np.allclose(
    base_sorted[initial_columns].to_numpy(),
    dqn_sorted[initial_columns].to_numpy()
)

print("\n===== EVALUATION PROTOCOL =====")

print("Same evaluation seeds:", same_seeds)
print("Same initial profiles:", same_profiles)

if not same_profiles:

    raise RuntimeError(
        "Baseline and DQN profiles do not match."
    )


# ==========================================
# COMPARISON TABLE
# ==========================================

comparison_names = [
    "Average Reward",
    "Reward Std",
    "Maximum Reward",
    "Minimum Reward",
    "Conversion Rate",
    "Eligible Conversion Rate",
    "Churn Rate",
    "Timeout Rate",
    "Qualified Disqualification",
    "Unjustified Disqualification",
    "Average Steps"
]

comparison_rows = []

for name in comparison_names:

    baseline_value = float(
        baseline_metrics[name]
    )

    dqn_value = float(
        metrics[name]
    )

    comparison_rows.append({

        "Metric": name,

        "Rule-Based": baseline_value,

        "DQN": dqn_value,

        "Difference": (
            dqn_value - baseline_value
        )

    })

comparison_df = pd.DataFrame(
    comparison_rows
)

comparison_df.to_csv(
    RESULTS_DIR / "baseline_comparison.csv",
    index=False
)

print("\n===== RULE-BASED VS DQN =====")

print(
    comparison_df.round(2).to_string(
        index=False
    )
)


# ==========================================
# PAIRED COMPARISON
# ==========================================

paired = baseline_episodes[
    ["seed", "total_reward", "conversion", "outcome", "steps"]
].merge(
    episodes_df[
        ["seed", "total_reward", "conversion", "outcome", "steps"]
    ],
    on="seed",
    suffixes=("_baseline", "_dqn"),
    validate="one_to_one"
)

paired["reward_difference"] = (
    paired["total_reward_dqn"]
    - paired["total_reward_baseline"]
)

paired.to_csv(
    RESULTS_DIR / "paired_comparison.csv",
    index=False
)

print("\n===== PAIRED PROSPECT ANALYSIS =====")

print(
    "DQN higher reward:",
    (paired["reward_difference"] > 1e-6).sum()
)

print(
    "Baseline higher reward:",
    (paired["reward_difference"] < -1e-6).sum()
)

print(
    "Equal reward:",
    (paired["reward_difference"].abs() <= 1e-6).sum()
)

print(
    "Converted by both:",
    (
        (paired["conversion_baseline"] == 1)
        & (paired["conversion_dqn"] == 1)
    ).sum()
)

print(
    "Converted only by DQN:",
    (
        (paired["conversion_baseline"] == 0)
        & (paired["conversion_dqn"] == 1)
    ).sum()
)

print(
    "Converted only by baseline:",
    (
        (paired["conversion_baseline"] == 1)
        & (paired["conversion_dqn"] == 0)
    ).sum()
)


# ==========================================
# PLOT 1: AVERAGE REWARD
# ==========================================

plt.figure(figsize=(8, 5))

bars = plt.bar(
    ["Rule-Based", "DQN"],
    [
        baseline_metrics["Average Reward"],
        metrics["Average Reward"]
    ],
    color=["#94A3B8", "#2563EB"]
)

plt.bar_label(bars, fmt="%.2f")

plt.ylabel("Average Reward")
plt.title("Rule-Based vs DQN - Average Reward")
plt.margins(y=0.15)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "reward_comparison.png",
    dpi=150
)

plt.close()


# ==========================================
# PLOT 2: REWARD DISTRIBUTION
# ==========================================

plt.figure(figsize=(11, 6))

bins = np.histogram_bin_edges(
    np.concatenate([
        baseline_episodes["total_reward"].to_numpy(),
        episodes_df["total_reward"].to_numpy()
    ]),
    bins=35
)

plt.hist(
    baseline_episodes["total_reward"],
    bins=bins,
    alpha=0.5,
    label="Rule-Based"
)

plt.hist(
    episodes_df["total_reward"],
    bins=bins,
    alpha=0.5,
    label="DQN"
)

plt.xlabel("Total Reward")
plt.ylabel("Number of Episodes")
plt.title("Rule-Based vs DQN - Reward Distribution")
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "reward_distribution.png",
    dpi=150
)

plt.close()


# ==========================================
# PLOT 3: CONVERSION COMPARISON
# ==========================================

labels = [
    "Conversion Rate",
    "Eligible Conversion Rate"
]

x = np.arange(len(labels))
width = 0.35

plt.figure(figsize=(10, 6))

bars1 = plt.bar(
    x - width / 2,
    [baseline_metrics[m] for m in labels],
    width,
    label="Rule-Based",
    color="#94A3B8"
)

bars2 = plt.bar(
    x + width / 2,
    [metrics[m] for m in labels],
    width,
    label="DQN",
    color="#2563EB"
)

plt.bar_label(bars1, fmt="%.2f%%")
plt.bar_label(bars2, fmt="%.2f%%")

plt.xticks(x, labels)
plt.ylim(0, 110)
plt.ylabel("Percentage (%)")
plt.title("Rule-Based vs DQN - Conversion")
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "conversion_comparison.png",
    dpi=150
)

plt.close()


# ==========================================
# PLOT 4: ACTION COMPARISON
# ==========================================

baseline_actions = (
    baseline_trajectories["action"]
    .value_counts(normalize=True) * 100
)

dqn_actions = (
    trajectories_df["action"]
    .value_counts(normalize=True) * 100
)

x = np.arange(len(ACTIONS))

plt.figure(figsize=(12, 6))

bars1 = plt.bar(
    x - width / 2,
    [baseline_actions.get(a, 0) for a in ACTIONS],
    width,
    label="Rule-Based",
    color="#94A3B8"
)

bars2 = plt.bar(
    x + width / 2,
    [dqn_actions.get(a, 0) for a in ACTIONS],
    width,
    label="DQN",
    color="#2563EB"
)

plt.bar_label(bars1, fmt="%.1f%%")
plt.bar_label(bars2, fmt="%.1f%%")

plt.xticks(x, ACTIONS)
plt.ylabel("Frequency (%)")
plt.title("Rule-Based vs DQN - Action Distribution")
plt.legend()
plt.margins(y=0.15)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "action_comparison.png",
    dpi=150
)

plt.close()


# ==========================================
# PLOT 5: OUTCOME COMPARISON
# ==========================================

baseline_outcomes = (
    baseline_episodes["outcome"]
    .value_counts(normalize=True) * 100
)

dqn_outcomes = (
    episodes_df["outcome"]
    .value_counts(normalize=True) * 100
)

x = np.arange(len(OUTCOMES))

plt.figure(figsize=(13, 6))

bars1 = plt.bar(
    x - width / 2,
    [baseline_outcomes.get(o, 0) for o in OUTCOMES],
    width,
    label="Rule-Based",
    color="#94A3B8"
)

bars2 = plt.bar(
    x + width / 2,
    [dqn_outcomes.get(o, 0) for o in OUTCOMES],
    width,
    label="DQN",
    color="#2563EB"
)

plt.bar_label(bars1, fmt="%.1f%%")
plt.bar_label(bars2, fmt="%.1f%%")

plt.xticks(
    x,
    OUTCOMES,
    rotation=20,
    ha="right"
)

plt.ylabel("Percentage (%)")
plt.title("Rule-Based vs DQN - Commercial Outcomes")
plt.legend()
plt.margins(y=0.15)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "outcome_comparison.png",
    dpi=150
)

plt.close()


# ==========================================
# PLOT 6: AVERAGE STEPS
# ==========================================

plt.figure(figsize=(8, 5))

bars = plt.bar(
    ["Rule-Based", "DQN"],
    [
        baseline_metrics["Average Steps"],
        metrics["Average Steps"]
    ],
    color=["#94A3B8", "#2563EB"]
)

plt.bar_label(bars, fmt="%.2f")

plt.ylim(0, 22)
plt.ylabel("Average Steps")
plt.title("Rule-Based vs DQN - Decision Efficiency")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "steps_comparison.png",
    dpi=150
)

plt.close()


# ==========================================
# SUCCESSFUL TRAJECTORY
# ==========================================

successful = trajectories_df[
    trajectories_df["outcome"] == "conversion"
]

if not successful.empty:

    episode_id = successful.iloc[0]["episode"]

    trajectory = trajectories_df[
        trajectories_df["episode"] == episode_id
    ]

    trajectory.to_csv(
        RESULTS_DIR / "successful_trajectory.csv",
        index=False
    )

    print("\n===== SUCCESSFUL DQN TRAJECTORY =====")

    print(
        trajectory[[
            "step",
            "action",
            "reaction",
            "reward",
            "selected_q_value",
            "next_readiness",
            "next_fatigue",
            "outcome"
        ]].round(3).to_string(index=False)
    )


# ==========================================
# UNJUSTIFIED DISQUALIFICATION ANALYSIS
# ==========================================

unjustified = episodes_df[
    episodes_df["outcome"]
    == "unjustified_disqualification"
]

unjustified.to_csv(
    RESULTS_DIR / "unjustified_disqualifications.csv",
    index=False
)

if not unjustified.empty:

    episode_id = unjustified.iloc[0]["episode"]

    trajectory = trajectories_df[
        trajectories_df["episode"] == episode_id
    ]

    trajectory.to_csv(
        RESULTS_DIR / "unjustified_trajectory.csv",
        index=False
    )

    print("\n===== UNJUSTIFIED DISQUALIFICATION EXAMPLE =====")

    print(
        trajectory[[
            "step",
            "action",
            "budget",
            "interest",
            "fatigue",
            "selected_q_value",
            "reward",
            "outcome"
        ]].round(3).to_string(index=False)
    )


# ==========================================
# END
# ==========================================

print("\nEvaluation completed successfully!")
print("No training was performed.")
print("Results saved in:", RESULTS_DIR)
