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
# 1. CONFIGURATION
# ==========================================

EPISODES = 1000
SEED = 10000

ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = ROOT / "results"

MODEL_PATH = (
    RESULTS_ROOT / "ddqn" / "training"
    / "ddqn_v31_model.pth"
)

RESULTS_DIR = (
    RESULTS_ROOT / "ddqn" / "evaluation"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ACTIONS = [
    "Email",
    "Call",
    "Demo",
    "Wait",
    "Disqualify"
]

STATE_NAMES = [
    "engagement",
    "interest",
    "budget",
    "readiness",
    "fatigue",
    "remaining_time"
]

OUTCOMES = [
    "conversion",
    "churn",
    "timeout",
    "qualified_disqualification",
    "unjustified_disqualification"
]

torch.set_num_threads(1)


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

env = SalesEnvV31()

model = DQN(
    int(env.observation_space.shape[0]),
    int(env.action_space.n)
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )
)

model.eval()
model.requires_grad_(False)

print("DDQN model loaded successfully!")


# ==========================================
# 3. GREEDY ACTION SELECTION
# ==========================================

@torch.no_grad()
def select_action(state):

    state_tensor = torch.as_tensor(
        state,
        dtype=torch.float32
    )

    q_values = model(state_tensor)

    action = q_values.argmax().item()

    return action, q_values.numpy()


# ==========================================
# 4. INDEPENDENT EVALUATION
# ==========================================

episode_logs = []
trajectory_logs = []

action_counts = Counter()
outcome_counts = Counter()

for episode in range(EPISODES):

    seed = SEED + episode

    state, _ = env.reset(seed=seed)

    initial_state = state.copy()

    total_reward = 0.0
    steps = 0
    done = False

    while not done:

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
            "seed": seed,
            "step": steps,
            "action": info["action"],
            "reaction": info["reaction"],
            "reward": float(reward),
            "outcome": info["outcome"],
            "selected_q_value": float(q_values[action])
        }

        for i, name in enumerate(STATE_NAMES):

            transition[name] = float(state[i])

            transition[f"next_{name}"] = float(
                next_state[i]
            )

        for i, name in enumerate(ACTIONS):

            transition[f"q_{name}"] = float(
                q_values[i]
            )

        trajectory_logs.append(transition)

        state = next_state

    outcome_counts[info["outcome"]] += 1

    episode_record = {
        "episode": episode + 1,
        "seed": seed,
        "total_reward": float(total_reward),
        "conversion": int(info["conversion"]),
        "churn": int(info["churn"]),
        "outcome": info["outcome"],
        "steps": steps
    }

    for i, name in enumerate(STATE_NAMES):

        episode_record[f"initial_{name}"] = float(
            initial_state[i]
        )

    episode_logs.append(episode_record)

    if (episode + 1) % 100 == 0:

        print(
            f"Evaluation: {episode + 1}/{EPISODES}"
        )

env.close()


# ==========================================
# 5. SAVE EVALUATION DATA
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
# 6. PERFORMANCE METRICS
# ==========================================

eligible = episodes_df[
    episodes_df["initial_budget"] >= 0.30
]

metrics = {

    "Agent": "DDQN",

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
        eligible["conversion"].mean() * 100
        if not eligible.empty else 0.0
    ),

    "Churn Rate": float(
        episodes_df["churn"].mean() * 100
    ),

    "Timeout Rate": float(
        outcome_counts["timeout"] / EPISODES * 100
    ),

    "Qualified Disqualification": float(
        outcome_counts["qualified_disqualification"]
        / EPISODES * 100
    ),

    "Unjustified Disqualification": float(
        outcome_counts["unjustified_disqualification"]
        / EPISODES * 100
    ),

    "Average Steps": float(
        episodes_df["steps"].mean()
    )
}

with open(
    RESULTS_DIR / "metrics.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(metrics, file, indent=4)

pd.DataFrame([metrics]).to_csv(
    RESULTS_DIR / "metrics.csv",
    index=False
)


# ==========================================
# 7. DISPLAY EVALUATION RESULTS
# ==========================================

print("\n===== DDQN V3.1 EVALUATION =====")

for key, value in metrics.items():

    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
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
# 8. LOAD PREVIOUS EVALUATIONS
# ==========================================

AGENT_DIRS = {

    "Rule-Based": (
        RESULTS_ROOT / "baseline"
    ),

    "DQN": (
        RESULTS_ROOT / "dqn" / "evaluation"
    )
}

all_metrics = {}
all_episodes = {}
all_trajectories = {}

for name, directory in AGENT_DIRS.items():

    all_metrics[name] = pd.read_csv(
        directory / "metrics.csv"
    ).iloc[0].to_dict()

    all_episodes[name] = pd.read_csv(
        directory / "episodes.csv"
    )

    all_trajectories[name] = pd.read_csv(
        directory / "trajectories.csv"
    )

all_metrics["DDQN"] = metrics
all_episodes["DDQN"] = episodes_df
all_trajectories["DDQN"] = trajectories_df


# ==========================================
# 9. VERIFY EVALUATION PROTOCOL
# ==========================================

initial_columns = [
    "initial_engagement",
    "initial_interest",
    "initial_budget",
    "initial_readiness",
    "initial_fatigue"
]

expected_seeds = np.arange(
    SEED, SEED + EPISODES
)

reference = episodes_df.sort_values("seed")

print("\n===== EVALUATION PROTOCOL =====")

for name, data in all_episodes.items():

    candidate = data.sort_values("seed")

    same_seeds = np.array_equal(
        expected_seeds,
        candidate["seed"].to_numpy()
    )

    same_profiles = same_seeds and np.allclose(
        reference[initial_columns].to_numpy(),
        candidate[initial_columns].to_numpy()
    )

    print(
        f"{name}: "
        f"Same seeds={same_seeds} | "
        f"Same profiles={same_profiles}"
    )

    if not same_profiles:

        raise RuntimeError(
            f"Evaluation protocol mismatch: {name}"
        )


# ==========================================
# 10. BENCHMARK COMPARISON
# ==========================================

AGENTS = [
    "Rule-Based",
    "DQN",
    "DDQN"
]

METRIC_NAMES = [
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

comparison = []

for metric in METRIC_NAMES:

    row = {"Metric": metric}

    for name in AGENTS:

        row[name] = float(
            all_metrics[name][metric]
        )

    comparison.append(row)

comparison_df = pd.DataFrame(comparison)

comparison_df.to_csv(
    RESULTS_DIR / "benchmark_comparison.csv",
    index=False
)

print("\n===== BENCHMARK COMPARISON =====")

print(
    comparison_df.round(2).to_string(index=False)
)


# ==========================================
# 11. PAIRED COMPARISONS
# ==========================================

for name in ["Rule-Based", "DQN"]:

    paired = all_episodes[name][[
        "seed",
        "total_reward",
        "conversion"
    ]].merge(
        episodes_df[[
            "seed",
            "total_reward",
            "conversion"
        ]],
        on="seed",
        suffixes=("_reference", "_ddqn"),
        validate="one_to_one"
    )

    paired["reward_difference"] = (
        paired["total_reward_ddqn"]
        - paired["total_reward_reference"]
    )

    print(f"\n===== {name} VS DDQN =====")

    print(
        "Average reward difference:",
        round(paired["reward_difference"].mean(), 4)
    )

    print(
        "DDQN higher reward:",
        (paired["reward_difference"] > 1e-6).sum()
    )

    print(
        "Reference higher reward:",
        (paired["reward_difference"] < -1e-6).sum()
    )

    print(
        "Equal reward:",
        (paired["reward_difference"].abs() <= 1e-6).sum()
    )

    print(
        "Converted by both:",
        (
            (paired["conversion_reference"] == 1)
            & (paired["conversion_ddqn"] == 1)
        ).sum()
    )

    print(
        "Converted only by DDQN:",
        (
            (paired["conversion_reference"] == 0)
            & (paired["conversion_ddqn"] == 1)
        ).sum()
    )

    print(
        "Converted only by reference:",
        (
            (paired["conversion_reference"] == 1)
            & (paired["conversion_ddqn"] == 0)
        ).sum()
    )

    print(
        "Converted by neither:",
        (
            (paired["conversion_reference"] == 0)
            & (paired["conversion_ddqn"] == 0)
        ).sum()
    )

    paired.to_csv(
        RESULTS_DIR / f"paired_{name.lower()}.csv",
        index=False
    )


# ==========================================
# 12. TRAJECTORY ANALYSIS
# ==========================================

successful = episodes_df[
    episodes_df["conversion"] == 1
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

    print("\n===== SUCCESSFUL DDQN TRAJECTORY =====")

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


# ==========================================
# 13. BENCHMARK CHARTS
# ==========================================

def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / filename,
        dpi=150
    )

    plt.close()


charts = [
    ("Average Reward", "reward_comparison.png"),
    ("Conversion Rate", "conversion_comparison.png"),
    ("Eligible Conversion Rate", "eligible_conversion_comparison.png"),
    ("Churn Rate", "churn_comparison.png"),
    ("Timeout Rate", "timeout_comparison.png"),
    ("Average Steps", "steps_comparison.png")
]

for metric, filename in charts:

    plt.figure(figsize=(9, 5))

    values = [
        all_metrics[name][metric]
        for name in AGENTS
    ]

    bars = plt.bar(AGENTS, values)

    plt.bar_label(bars, fmt="%.2f")
    plt.ylabel(metric)
    plt.title(f"SmartSales V3.1 - {metric}")
    plt.margins(y=0.2)

    save_plot(filename)


# ==========================================
# 14. ACTION DISTRIBUTION
# ==========================================

action_df = pd.DataFrame({

    name: (
        all_trajectories[name]["action"]
        .value_counts(normalize=True)
        .reindex(ACTIONS, fill_value=0) * 100
    )

    for name in AGENTS
})

action_df.to_csv(
    RESULTS_DIR / "action_comparison.csv"
)

action_df.plot(
    kind="bar",
    figsize=(11, 6)
)

plt.ylabel("Frequency (%)")
plt.title("SmartSales - Action Distribution")
plt.xticks(rotation=0)

save_plot("action_comparison.png")


# ==========================================
# 15. OUTCOME DISTRIBUTION
# ==========================================

outcome_df = pd.DataFrame({

    name: (
        all_episodes[name]["outcome"]
        .value_counts(normalize=True)
        .reindex(OUTCOMES, fill_value=0) * 100
    )

    for name in AGENTS
})

outcome_df.to_csv(
    RESULTS_DIR / "outcome_comparison.csv"
)

outcome_df.T.plot(
    kind="bar",
    stacked=True,
    figsize=(11, 6)
)

plt.ylabel("Percentage (%)")
plt.title("SmartSales - Commercial Outcomes")
plt.xticks(rotation=0)

plt.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

save_plot("outcome_comparison.png")


# ==========================================
# 16. REWARD DISTRIBUTION
# ==========================================

plt.figure(figsize=(11, 6))

bins = np.histogram_bin_edges(
    np.concatenate([
        all_episodes[name]["total_reward"].to_numpy()
        for name in AGENTS
    ]),
    bins=35
)

for name in AGENTS:

    plt.hist(
        all_episodes[name]["total_reward"],
        bins=bins,
        alpha=0.4,
        label=name
    )

plt.xlabel("Total Reward")
plt.ylabel("Episodes")
plt.title("SmartSales - Reward Distribution")
plt.legend()

save_plot("reward_distribution.png")

print("\nDDQN evaluation completed successfully!")
print("No retraining was performed.")
print("Results saved in:", RESULTS_DIR)
