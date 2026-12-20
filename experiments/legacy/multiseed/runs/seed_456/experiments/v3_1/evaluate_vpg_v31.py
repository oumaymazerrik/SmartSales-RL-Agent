import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from pathlib import Path
from collections import Counter
from torch.distributions import Categorical

from experiments.v3_1.sales_env_v31 import SalesEnvV31
from experiments.v3_1.vpg_v31 import PolicyNetwork


# ==========================================
# CONFIGURATION
# ==========================================

EPISODES = 1000
SEED = 10000
POLICY_SEED = 42
GAMMA = 0.99

ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = ROOT / "results"

MODEL_PATH = (
    RESULTS_ROOT / "vpg" / "training"
    / "vpg_v31_model.pth"
)

RESULTS_DIR = (
    RESULTS_ROOT / "vpg" / "evaluation"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ACTIONS = [
    "Email", "Call", "Demo",
    "Wait", "Disqualify"
]

STATE_NAMES = [
    "engagement", "interest", "budget",
    "readiness", "fatigue", "remaining_time"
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
# LOAD MODEL
# ==========================================

env = SalesEnvV31()

model = PolicyNetwork(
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

print("VPG model loaded successfully!")


# ==========================================
# ACTION SELECTION
# ==========================================

@torch.no_grad()
def select_action(state, mode):

    state_tensor = torch.as_tensor(
        state,
        dtype=torch.float32
    )

    probabilities = model(state_tensor)

    distribution = Categorical(
        probs=probabilities
    )

    if mode == "stochastic":

        action = distribution.sample().item()

    elif mode == "greedy":

        action = probabilities.argmax().item()

    else:

        raise ValueError("Invalid evaluation mode")

    return (
        action,
        probabilities.numpy(),
        distribution.entropy().item()
    )


# ==========================================
# EVALUATION
# ==========================================

def evaluate(mode):

    output_dir = RESULTS_DIR / mode

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    episode_logs = []
    trajectory_logs = []

    action_counts = Counter()
    outcome_counts = Counter()

    for episode in range(EPISODES):

        torch.manual_seed(
            POLICY_SEED + episode
        )

        seed = SEED + episode

        state, _ = env.reset(seed=seed)

        initial_state = state.copy()

        done = False
        steps = 0
        total_reward = 0.0

        entropies = []
        rewards = []
        transitions = []

        while not done:

            action, probabilities, entropy = (
                select_action(state, mode)
            )

            next_state, reward, terminated, truncated, info = (
                env.step(action)
            )

            done = terminated or truncated

            steps += 1
            total_reward += reward

            rewards.append(float(reward))
            entropies.append(entropy)

            action_counts[info["action"]] += 1

            transition = {
                "episode": episode + 1,
                "seed": seed,
                "step": steps,
                "action": info["action"],
                "reaction": info["reaction"],
                "reward": float(reward),
                "outcome": info["outcome"],
                "selected_probability": float(
                    probabilities[action]
                ),
                "entropy": entropy
            }

            for i, name in enumerate(STATE_NAMES):

                transition[name] = float(state[i])

                transition[f"next_{name}"] = float(
                    next_state[i]
                )

            for i, name in enumerate(ACTIONS):

                transition[f"prob_{name}"] = float(
                    probabilities[i]
                )

            transitions.append(transition)

            state = next_state

        G = 0.0
        returns = []

        for reward in reversed(rewards):

            G = reward + GAMMA * G
            returns.append(G)

        returns.reverse()

        for i, transition in enumerate(transitions):

            transition["discounted_return"] = returns[i]

            trajectory_logs.append(transition)

        outcome_counts[info["outcome"]] += 1

        record = {
            "episode": episode + 1,
            "seed": seed,
            "total_reward": float(total_reward),
            "discounted_return": float(returns[0]),
            "conversion": int(info["conversion"]),
            "churn": int(info["churn"]),
            "outcome": info["outcome"],
            "steps": steps,
            "average_entropy": float(np.mean(entropies)),
            "initial_entropy": float(entropies[0])
        }

        for i, name in enumerate(STATE_NAMES):

            record[f"initial_{name}"] = float(
                initial_state[i]
            )

        episode_logs.append(record)

        if (episode + 1) % 100 == 0:

            print(f"{mode}: {episode + 1}/{EPISODES}")

    episodes = pd.DataFrame(episode_logs)

    trajectories = pd.DataFrame(trajectory_logs)

    episodes.to_csv(
        output_dir / "episodes.csv",
        index=False
    )

    trajectories.to_csv(
        output_dir / "trajectories.csv",
        index=False
    )

    eligible = episodes[
        episodes["initial_budget"] >= 0.30
    ]

    metrics = {
        "Agent": f"VPG {mode.title()}",
        "Episodes": EPISODES,

        "Average Reward": float(
            episodes["total_reward"].mean()
        ),

        "Reward Std": float(
            episodes["total_reward"].std()
        ),

        "Maximum Reward": float(
            episodes["total_reward"].max()
        ),

        "Minimum Reward": float(
            episodes["total_reward"].min()
        ),

        "Conversion Rate": float(
            episodes["conversion"].mean() * 100
        ),

        "Eligible Conversion Rate": float(
            eligible["conversion"].mean() * 100
            if not eligible.empty else 0
        ),

        "Churn Rate": float(
            episodes["churn"].mean() * 100
        ),

        "Timeout Rate":
            outcome_counts["timeout"] / EPISODES * 100,

        "Qualified Disqualification":
            outcome_counts["qualified_disqualification"]
            / EPISODES * 100,

        "Unjustified Disqualification":
            outcome_counts["unjustified_disqualification"]
            / EPISODES * 100,

        "Average Steps": float(
            episodes["steps"].mean()
        ),

        "Average Entropy": float(
            trajectories["entropy"].mean()
        ),

        "Initial State Entropy": float(
            episodes["initial_entropy"].mean()
        ),

        "Normalized Entropy": float(
            trajectories["entropy"].mean()
            / np.log(len(ACTIONS))
        )
    }

    with open(
        output_dir / "metrics.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(metrics, f, indent=4)

    pd.DataFrame([metrics]).to_csv(
        output_dir / "metrics.csv",
        index=False
    )

    print(f"\n===== VPG {mode.upper()} EVALUATION =====")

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

    filenames = {
        "conversion": "successful_trajectory.csv",
        "churn": "churn_trajectory.csv",
        "timeout": "timeout_trajectory.csv",
        "qualified_disqualification":
            "qualified_trajectory.csv",
        "unjustified_disqualification":
            "unjustified_trajectory.csv"
    }

    for outcome, filename in filenames.items():

        selected = episodes[
            episodes["outcome"] == outcome
        ]

        if selected.empty:
            continue

        episode_id = selected.iloc[0]["episode"]

        trajectory = trajectories[
            trajectories["episode"] == episode_id
        ]

        trajectory.to_csv(
            output_dir / filename,
            index=False
        )

        print(f"\n===== {mode.upper()} - {outcome} =====")

        print(
            trajectory[[
                "step",
                "action",
                "reaction",
                "reward",
                "selected_probability",
                "entropy",
                "next_readiness",
                "next_fatigue",
                "outcome"
            ]].round(3).to_string(index=False)
        )

    return metrics, episodes, trajectories


# ==========================================
# RUN BOTH MODES
# ==========================================

stoch_metrics, stoch_episodes, stoch_trajectories = (
    evaluate("stochastic")
)

greedy_metrics, greedy_episodes, greedy_trajectories = (
    evaluate("greedy")
)

env.close()


# ==========================================
# LOAD BENCHMARK RESULTS
# ==========================================

directories = {
    "Rule-Based": RESULTS_ROOT / "baseline",
    "DQN": RESULTS_ROOT / "dqn" / "evaluation",
    "DDQN": RESULTS_ROOT / "ddqn" / "evaluation"
}

all_metrics = {}
all_episodes = {}
all_trajectories = {}

for name, directory in directories.items():

    all_metrics[name] = pd.read_csv(
        directory / "metrics.csv"
    ).iloc[0].to_dict()

    all_episodes[name] = pd.read_csv(
        directory / "episodes.csv"
    )

    all_trajectories[name] = pd.read_csv(
        directory / "trajectories.csv"
    )

all_metrics["VPG Stochastic"] = stoch_metrics
all_metrics["VPG Greedy"] = greedy_metrics

all_episodes["VPG Stochastic"] = stoch_episodes
all_episodes["VPG Greedy"] = greedy_episodes

all_trajectories["VPG Stochastic"] = stoch_trajectories
all_trajectories["VPG Greedy"] = greedy_trajectories


# ==========================================
# VERIFY EVALUATION PROTOCOL
# ==========================================

columns = [
    "initial_engagement",
    "initial_interest",
    "initial_budget",
    "initial_readiness",
    "initial_fatigue"
]

reference = all_episodes[
    "Rule-Based"
].sort_values("seed")

expected_seeds = np.arange(
    SEED, SEED + EPISODES
)

print("\n===== EVALUATION PROTOCOL =====")

for name, data in all_episodes.items():

    candidate = data.sort_values("seed")

    same_seeds = np.array_equal(
        expected_seeds,
        candidate["seed"].to_numpy()
    )

    same_profiles = same_seeds and np.allclose(
        reference[columns].to_numpy(),
        candidate[columns].to_numpy()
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
# BENCHMARK
# ==========================================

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

comparison = pd.DataFrame([
    {
        "Metric": metric,
        **{
            name: float(values[metric])
            for name, values in all_metrics.items()
        }
    }
    for metric in METRIC_NAMES
])

comparison.to_csv(
    RESULTS_DIR / "benchmark_comparison.csv",
    index=False
)

print("\n===== BENCHMARK COMPARISON =====")

print(
    comparison.round(2).to_string(index=False)
)


# ==========================================
# PAIRED COMPARISONS
# ==========================================

for candidate_name in [
    "VPG Stochastic",
    "VPG Greedy"
]:

    references = [
        "Rule-Based",
        "DQN",
        "DDQN"
    ]

    if candidate_name == "VPG Greedy":
        references.append("VPG Stochastic")

    for reference_name in references:

        paired = all_episodes[reference_name][[
            "seed", "total_reward", "conversion"
        ]].merge(
            all_episodes[candidate_name][[
                "seed", "total_reward", "conversion"
            ]],
            on="seed",
            suffixes=("_reference", "_candidate"),
            validate="one_to_one"
        )

        paired["reward_difference"] = (
            paired["total_reward_candidate"]
            - paired["total_reward_reference"]
        )

        print(
            f"\n===== {reference_name} VS "
            f"{candidate_name} ====="
        )

        print(
            "Average reward difference:",
            round(paired["reward_difference"].mean(), 4)
        )

        print(
            "Candidate higher reward:",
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
                & (paired["conversion_candidate"] == 1)
            ).sum()
        )

        print(
            "Converted only by candidate:",
            (
                (paired["conversion_reference"] == 0)
                & (paired["conversion_candidate"] == 1)
            ).sum()
        )

        print(
            "Converted only by reference:",
            (
                (paired["conversion_reference"] == 1)
                & (paired["conversion_candidate"] == 0)
            ).sum()
        )

        filename = (
            f"paired_{reference_name}_{candidate_name}.csv"
            .lower()
            .replace(" ", "_")
        )

        paired.to_csv(
            RESULTS_DIR / filename,
            index=False
        )


# ==========================================
# GRAPHICS
# ==========================================

def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / filename,
        dpi=150
    )

    plt.close()


for metric, filename in [

    ("Average Reward", "reward_comparison.png"),

    ("Conversion Rate", "conversion_comparison.png"),

    ("Eligible Conversion Rate",
     "eligible_conversion_comparison.png"),

    ("Churn Rate", "churn_comparison.png"),

    ("Timeout Rate", "timeout_comparison.png"),

    ("Average Steps", "steps_comparison.png"),

    ("Unjustified Disqualification",
     "disqualification_comparison.png")
]:

    plt.figure(figsize=(12, 5))

    bars = plt.bar(
        list(all_metrics),
        [values[metric] for values in all_metrics.values()]
    )

    plt.bar_label(bars, fmt="%.2f")
    plt.ylabel(metric)
    plt.title(f"SmartSales - {metric}")
    plt.xticks(rotation=15)
    plt.margins(y=0.2)

    save_plot(filename)


action_df = pd.DataFrame({

    name: (
        data["action"]
        .value_counts(normalize=True)
        .reindex(ACTIONS, fill_value=0) * 100
    )

    for name, data in all_trajectories.items()
})

action_df.to_csv(
    RESULTS_DIR / "action_comparison.csv"
)

action_df.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("SmartSales - Action Distribution")
plt.ylabel("Frequency (%)")
plt.xticks(rotation=0)

save_plot("action_comparison.png")


outcome_df = pd.DataFrame({

    name: (
        data["outcome"]
        .value_counts(normalize=True)
        .reindex(OUTCOMES, fill_value=0) * 100
    )

    for name, data in all_episodes.items()
})

outcome_df.to_csv(
    RESULTS_DIR / "outcome_comparison.csv"
)

outcome_df.T.plot(
    kind="bar",
    stacked=True,
    figsize=(12, 6)
)

plt.title("SmartSales - Commercial Outcomes")
plt.ylabel("Percentage (%)")
plt.xticks(rotation=15)

plt.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

save_plot("outcome_comparison.png")


plt.figure(figsize=(12, 6))

bins = np.histogram_bin_edges(
    np.concatenate([
        data["total_reward"].to_numpy()
        for data in all_episodes.values()
    ]),
    bins=35
)

for name, data in all_episodes.items():

    plt.hist(
        data["total_reward"],
        bins=bins,
        alpha=0.3,
        label=name
    )

plt.xlabel("Total Reward")
plt.ylabel("Episodes")
plt.title("SmartSales - Reward Distribution")
plt.legend()

save_plot("reward_distribution.png")


plt.figure(figsize=(8, 5))

bars = plt.bar(
    ["VPG Stochastic", "VPG Greedy"],
    [
        stoch_metrics["Average Entropy"],
        greedy_metrics["Average Entropy"]
    ]
)

plt.bar_label(bars, fmt="%.4f")

plt.axhline(
    np.log(len(ACTIONS)),
    linestyle="--",
    label="Maximum entropy"
)

plt.ylabel("Entropy")
plt.title("VPG - Policy Entropy")
plt.legend()
plt.ylim(0, 1.85)

save_plot("entropy_comparison.png")

print("\nVPG evaluation completed successfully!")
print("No retraining was performed.")
print("Results saved in:", RESULTS_DIR)
