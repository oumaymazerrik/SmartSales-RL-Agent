import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from pathlib import Path
from torch.distributions import Categorical

from experiments.v3_1.sales_env_v31 import SalesEnvV31
from experiments.v3_1.ppo_v31 import ActorCritic


# CONFIGURATION

EPISODES = 1000
SEED = 10000
POLICY_SEED = 42
GAMMA = 0.99

ROOT = Path(__file__).resolve().parent / "results"
OUTPUT = ROOT / "ppo" / "evaluation"

OUTPUT.mkdir(parents=True, exist_ok=True)

ACTIONS = [
    "Email", "Call", "Demo",
    "Wait", "Disqualify"
]

STATES = [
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

env = SalesEnvV31()

model = ActorCritic(
    int(env.observation_space.shape[0]),
    int(env.action_space.n)
)

model.load_state_dict(
    torch.load(
        ROOT / "ppo/training/ppo_v31_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()
model.requires_grad_(False)

print("PPO model loaded successfully!")


# EVALUATION

@torch.no_grad()
def evaluate(mode):

    folder = OUTPUT / mode
    folder.mkdir(parents=True, exist_ok=True)

    episodes = []
    trajectories = []

    for episode in range(EPISODES):

        seed = SEED + episode

        torch.manual_seed(POLICY_SEED + episode)

        state, _ = env.reset(seed=seed)

        initial = state.copy()
        transitions = []
        rewards = []

        done = False

        while not done:

            probabilities, value = model(
                torch.as_tensor(
                    state, dtype=torch.float32
                )
            )

            distribution = Categorical(
                probs=probabilities
            )

            if mode == "stochastic":
                action = distribution.sample().item()
            else:
                action = probabilities.argmax().item()

            next_state, reward, terminated, truncated, info = (
                env.step(action)
            )

            done = terminated or truncated

            rewards.append(float(reward))

            row = {
                "episode": episode + 1,
                "seed": seed,
                "step": len(rewards),
                "action": info["action"],
                "reaction": info["reaction"],
                "reward": float(reward),
                "outcome": info["outcome"],
                "state_value": value.item(),
                "entropy": distribution.entropy().item(),
                "selected_probability":
                    probabilities[action].item()
            }

            for i, name in enumerate(STATES):
                row[name] = float(state[i])
                row[f"next_{name}"] = float(next_state[i])

            for i, name in enumerate(ACTIONS):
                row[f"prob_{name}"] = probabilities[i].item()

            transitions.append(row)

            state = next_state

        # Discounted returns

        G = 0.0

        if truncated and not terminated:

            _, final_value = model(
                torch.as_tensor(
                    state, dtype=torch.float32
                )
            )

            G = final_value.item()

        for row in reversed(transitions):

            G = row["reward"] + GAMMA * G

            row["discounted_return"] = G

            row["value_error"] = (
                G - row["state_value"]
            )

        trajectories.extend(transitions)

        record = {
            "episode": episode + 1,
            "seed": seed,
            "total_reward": sum(rewards),
            "discounted_return":
                transitions[0]["discounted_return"],
            "conversion": int(info["conversion"]),
            "churn": int(info["churn"]),
            "outcome": info["outcome"],
            "steps": len(rewards),
            "initial_entropy": transitions[0]["entropy"],
            "initial_state_value":
                transitions[0]["state_value"],
            "average_entropy": float(np.mean([
                row["entropy"] for row in transitions
            ]))
        }

        for i, name in enumerate(STATES):
            record[f"initial_{name}"] = float(initial[i])

        episodes.append(record)

        if (episode + 1) % 100 == 0:
            print(f"{mode}: {episode + 1}/{EPISODES}")

    ep = pd.DataFrame(episodes)
    tr = pd.DataFrame(trajectories)

    ep.to_csv(folder / "episodes.csv", index=False)
    tr.to_csv(folder / "trajectories.csv", index=False)

    eligible = ep[ep["initial_budget"] >= 0.30]

    outcomes = ep["outcome"].value_counts()

    errors = tr["value_error"].to_numpy()
    returns = tr["discounted_return"].to_numpy()

    metrics = {
        "Agent": f"PPO {mode.title()}",
        "Episodes": EPISODES,
        "Average Reward": float(ep["total_reward"].mean()),
        "Reward Std": float(ep["total_reward"].std()),
        "Maximum Reward": float(ep["total_reward"].max()),
        "Minimum Reward": float(ep["total_reward"].min()),
        "Conversion Rate": float(ep["conversion"].mean() * 100),
        "Eligible Conversion Rate": float(
            eligible["conversion"].mean() * 100
            if not eligible.empty else 0.0
        ),
        "Churn Rate": float(ep["churn"].mean() * 100),
        "Timeout Rate": float(
            outcomes.get("timeout", 0) / EPISODES * 100
        ),
        "Qualified Disqualification": float(
            outcomes.get("qualified_disqualification", 0)
            / EPISODES * 100
        ),
        "Unjustified Disqualification": float(
            outcomes.get("unjustified_disqualification", 0)
            / EPISODES * 100
        ),
        "Average Steps": float(ep["steps"].mean()),
        "Average Entropy": float(tr["entropy"].mean()),
        "Initial State Entropy": float(
            ep["initial_entropy"].mean()
        ),
        "Normalized Entropy": float(
            tr["entropy"].mean() / np.log(len(ACTIONS))
        ),
        "Critic MAE": float(np.abs(errors).mean()),
        "Critic RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "Critic Explained Variance": float(
            1 - np.var(errors) / np.var(returns)
        ) if np.var(returns) > 0 else None
    }

    with open(folder / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    pd.DataFrame([metrics]).to_csv(
        folder / "metrics.csv", index=False
    )

    print(f"\n===== PPO {mode.upper()} EVALUATION =====")

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\n===== OUTCOME DISTRIBUTION =====")
    print(outcomes)

    print("\n===== ACTION DISTRIBUTION =====")

    print(
        (tr["action"].value_counts(normalize=True) * 100)
        .reindex(ACTIONS, fill_value=0).round(2)
    )

    # Representative trajectories

    for outcome in OUTCOMES:

        selected = ep[ep["outcome"] == outcome]

        if selected.empty:
            continue

        episode_id = selected.iloc[0]["episode"]

        trajectory = tr[tr["episode"] == episode_id]

        trajectory.to_csv(
            folder / f"{outcome}_trajectory.csv",
            index=False
        )

        if outcome == "conversion":

            trajectory.to_csv(
                folder / "successful_trajectory.csv",
                index=False
            )

            print("\n===== SUCCESSFUL TRAJECTORY =====")

            print(trajectory[[
                "step", "action", "reaction",
                "reward", "selected_probability",
                "state_value", "discounted_return",
                "next_readiness", "next_fatigue"
            ]].round(3).to_string(index=False))

    # Critic predictions

    plt.figure(figsize=(7, 7))

    plt.scatter(
        returns,
        tr["state_value"],
        alpha=0.25,
        s=10
    )

    low = min(returns.min(), tr["state_value"].min())
    high = max(returns.max(), tr["state_value"].max())

    plt.plot([low, high], [low, high], "--")

    plt.xlabel("Observed Discounted Return")
    plt.ylabel("Predicted State Value")
    plt.title(f"PPO {mode.title()} - Critic Predictions")
    plt.tight_layout()

    plt.savefig(
        folder / "critic_predictions.png",
        dpi=150
    )

    plt.close()

    return metrics, ep, tr


# RUN BOTH EVALUATIONS

stoch_m, stoch_ep, stoch_tr = evaluate("stochastic")
greedy_m, greedy_ep, greedy_tr = evaluate("greedy")

env.close()


# LOAD ALL AGENTS

directories = {
    "Rule-Based": ROOT / "baseline",
    "DQN": ROOT / "dqn/evaluation",
    "DDQN": ROOT / "ddqn/evaluation",
    "VPG Stochastic": ROOT / "vpg/evaluation/stochastic",
    "VPG Greedy": ROOT / "vpg/evaluation/greedy"
}

metrics = {}
episodes = {}
trajectories = {}

for name, folder in directories.items():

    metrics[name] = pd.read_csv(
        folder / "metrics.csv"
    ).iloc[0].to_dict()

    episodes[name] = pd.read_csv(folder / "episodes.csv")
    trajectories[name] = pd.read_csv(folder / "trajectories.csv")

metrics["PPO Stochastic"] = stoch_m
metrics["PPO Greedy"] = greedy_m

episodes["PPO Stochastic"] = stoch_ep
episodes["PPO Greedy"] = greedy_ep

trajectories["PPO Stochastic"] = stoch_tr
trajectories["PPO Greedy"] = greedy_tr


# VERIFY PROTOCOL

columns = [
    "initial_engagement",
    "initial_interest",
    "initial_budget",
    "initial_readiness",
    "initial_fatigue"
]

reference = episodes["Rule-Based"].sort_values("seed")

print("\n===== EVALUATION PROTOCOL =====")

for name, data in episodes.items():

    data = data.sort_values("seed")

    same_seeds = np.array_equal(
        data["seed"].to_numpy(),
        np.arange(SEED, SEED + EPISODES)
    )

    same_profiles = same_seeds and np.allclose(
        data[columns].to_numpy(),
        reference[columns].to_numpy()
    )

    print(
        f"{name}: Same seeds={same_seeds} | "
        f"Same profiles={same_profiles}"
    )

    if not same_profiles:
        raise RuntimeError(f"Protocol mismatch: {name}")


# GLOBAL BENCHMARK

METRICS = [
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

benchmark = pd.DataFrame([
    {
        "Metric": metric,
        **{
            name: float(values[metric])
            for name, values in metrics.items()
        }
    }
    for metric in METRICS
])

benchmark.to_csv(
    OUTPUT / "full_benchmark.csv", index=False
)

main_agents = [
    "Rule-Based",
    "DQN",
    "DDQN",
    "VPG Stochastic",
    "PPO Stochastic"
]

benchmark[["Metric"] + main_agents].to_csv(
    OUTPUT / "main_benchmark.csv",
    index=False
)

print("\n===== FULL BENCHMARK =====")
print(benchmark.round(2).to_string(index=False))


# PAIRED COMPARISONS

for candidate in ["PPO Stochastic", "PPO Greedy"]:

    for ref in main_agents[:-1]:

        paired = episodes[ref][[
            "seed", "total_reward", "conversion"
        ]].merge(
            episodes[candidate][[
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

        filename = (
            f"paired_{ref}_{candidate}.csv"
            .lower().replace(" ", "_")
        )

        paired.to_csv(OUTPUT / filename, index=False)

        print(f"\n===== {ref} VS {candidate} =====")

        print(
            "Average reward difference:",
            round(paired["reward_difference"].mean(), 4)
        )

        print(
            "Converted only by candidate:",
            (
                (paired["conversion_candidate"] == 1)
                & (paired["conversion_reference"] == 0)
            ).sum()
        )

        print(
            "Converted only by reference:",
            (
                (paired["conversion_candidate"] == 0)
                & (paired["conversion_reference"] == 1)
            ).sum()
        )


# CHARTS

def save_plot(filename):

    plt.tight_layout()
    plt.savefig(OUTPUT / filename, dpi=150)
    plt.close()


for metric, filename in [

    ("Average Reward", "reward_comparison.png"),
    ("Conversion Rate", "conversion_comparison.png"),
    ("Eligible Conversion Rate", "eligible_conversion_comparison.png"),
    ("Churn Rate", "churn_comparison.png"),
    ("Timeout Rate", "timeout_comparison.png"),
    ("Average Steps", "steps_comparison.png"),
    ("Unjustified Disqualification", "disqualification_comparison.png")

]:

    plt.figure(figsize=(12, 5))

    bars = plt.bar(
        list(metrics),
        [v[metric] for v in metrics.values()]
    )

    plt.bar_label(bars, fmt="%.2f")
    plt.ylabel(metric)
    plt.title(f"SmartSales V3.1 - {metric}")
    plt.xticks(rotation=20)
    plt.margins(y=0.2)

    save_plot(filename)


# ACTION DISTRIBUTION

action_df = pd.DataFrame({

    name: (
        data["action"]
        .value_counts(normalize=True)
        .reindex(ACTIONS, fill_value=0) * 100
    )

    for name, data in trajectories.items()
})

action_df.to_csv(OUTPUT / "action_comparison.csv")

action_df.plot(kind="bar", figsize=(13, 6))

plt.ylabel("Frequency (%)")
plt.title("SmartSales - Action Distribution")
plt.xticks(rotation=0)

save_plot("action_comparison.png")


# OUTCOME DISTRIBUTION

outcome_df = pd.DataFrame({

    name: (
        data["outcome"]
        .value_counts(normalize=True)
        .reindex(OUTCOMES, fill_value=0) * 100
    )

    for name, data in episodes.items()
})

outcome_df.to_csv(OUTPUT / "outcome_comparison.csv")

outcome_df.T.plot(
    kind="bar",
    stacked=True,
    figsize=(13, 6)
)

plt.ylabel("Percentage (%)")
plt.title("SmartSales - Commercial Outcomes")
plt.xticks(rotation=20)
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")

save_plot("outcome_comparison.png")


# REWARD DISTRIBUTION

plt.figure(figsize=(12, 6))

bins = np.histogram_bin_edges(
    np.concatenate([
        episodes[name]["total_reward"].to_numpy()
        for name in main_agents
    ]),
    bins=35
)

for name in main_agents:

    plt.hist(
        episodes[name]["total_reward"],
        bins=bins,
        alpha=0.3,
        label=name
    )

plt.xlabel("Total Reward")
plt.ylabel("Episodes")
plt.legend()

save_plot("reward_distribution.png")


# POLICY ENTROPY

policy_agents = [
    "VPG Stochastic",
    "VPG Greedy",
    "PPO Stochastic",
    "PPO Greedy"
]

entropy_df = pd.DataFrame([{
    "Agent": name,
    "Average Entropy": metrics[name]["Average Entropy"],
    "Initial State Entropy":
        metrics[name]["Initial State Entropy"],
    "Normalized Entropy": metrics[name]["Normalized Entropy"]
} for name in policy_agents])

entropy_df.to_csv(
    OUTPUT / "entropy_comparison.csv", index=False
)

plt.figure(figsize=(10, 5))

bars = plt.bar(
    entropy_df["Agent"],
    entropy_df["Average Entropy"]
)

plt.bar_label(bars, fmt="%.4f")

plt.axhline(
    np.log(len(ACTIONS)),
    linestyle="--",
    label="Maximum entropy"
)

plt.ylabel("Entropy")
plt.title("VPG vs PPO - Policy Entropy")
plt.xticks(rotation=15)
plt.legend()
plt.ylim(0, 1.85)

save_plot("entropy_comparison.png")

print("\n===== POLICY ENTROPY COMPARISON =====")
print(entropy_df.round(4).to_string(index=False))


# PROVISIONAL RANKING

ranking = pd.DataFrame([{

    "Agent": name,
    "Average Reward": values["Average Reward"],
    "Conversion Rate": values["Conversion Rate"],
    "Churn Rate": values["Churn Rate"],
    "Average Steps": values["Average Steps"]

} for name, values in metrics.items()])

ranking = ranking.sort_values(
    "Average Reward",
    ascending=False
).reset_index(drop=True)

ranking.insert(0, "Rank", range(1, len(ranking) + 1))

ranking.to_csv(
    OUTPUT / "provisional_ranking.csv", index=False
)

print("\n===== PROVISIONAL RANKING =====")
print(ranking.round(2).to_string(index=False))

print("\nPPO evaluation completed successfully!")
print("No retraining was performed.")
print("Results saved in:", OUTPUT)
