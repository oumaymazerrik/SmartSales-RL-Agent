import random
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from pathlib import Path
from collections import Counter

from experiments.v3_1.sales_env_v31 import SalesEnvV31
from experiments.v3_1.vpg_v31 import PolicyNetwork


# ==========================================
# CONFIGURATION
# ==========================================

SEED = 123
EPISODES = 10000
GAMMA = 0.99
LR = 0.001
MAX_GRAD_NORM = 10.0

RESULTS_DIR = (
    Path(__file__).resolve().parent
    / "results" / "vpg" / "training"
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


# ==========================================
# INITIALIZATION
# ==========================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)

env = SalesEnvV31()
env.action_space.seed(SEED)

state_dim = int(env.observation_space.shape[0])
action_dim = int(env.action_space.n)

model = PolicyNetwork(state_dim, action_dim)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

training_logs = []
trajectory_logs = []

action_counts = Counter()
outcome_counts = Counter()


# ==========================================
# DISCOUNTED RETURNS
# ==========================================

def compute_returns(rewards):

    returns = []
    G = 0.0

    for reward in reversed(rewards):
        G = reward + GAMMA * G
        returns.append(G)

    returns.reverse()

    return torch.tensor(
        returns,
        dtype=torch.float32
    )


# ==========================================
# POLICY OPTIMIZATION
# ==========================================

def optimize_policy(log_probs, rewards):

    returns = compute_returns(rewards)

    log_probs = torch.stack(log_probs)

    discounts = torch.tensor(
        [GAMMA ** t for t in range(len(rewards))],
        dtype=torch.float32
    )

    policy_loss = -(
        discounts * returns * log_probs
    ).sum()

    optimizer.zero_grad()

    policy_loss.backward()

    gradient_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        MAX_GRAD_NORM
    )

    optimizer.step()

    return (
        policy_loss.item(),
        float(gradient_norm),
        returns.numpy()
    )


# ==========================================
# TRAINING LOOP
# ==========================================

print("Starting VPG V3.1 Training...")

for episode in range(EPISODES):

    state, _ = env.reset(
        seed=1020000 + SEED + episode
    )

    initial_state = state.copy()

    done = False
    steps = 0
    total_reward = 0.0

    rewards = []
    log_probs = []
    episode_transitions = []
    episode_entropies = []

    while not done:

        with torch.no_grad():

            probabilities = model(
                torch.as_tensor(
                    state,
                    dtype=torch.float32
                )
            ).numpy()

        action, log_prob = model.select_action(state)

        next_state, reward, terminated, truncated, info = (
            env.step(action)
        )

        done = terminated or truncated

        rewards.append(float(reward))
        log_probs.append(log_prob)

        total_reward += reward
        steps += 1

        action_counts[info["action"]] += 1

        entropy = float(
            -np.sum(
                probabilities *
                np.log(np.clip(probabilities, 1e-12, 1))
            )
        )

        episode_entropies.append(entropy)

        transition = {
            "episode": episode + 1,
            "seed": 1020000 + SEED + episode,
            "step": steps,
            "action": info["action"],
            "reaction": info["reaction"],
            "reward": float(reward),
            "outcome": info["outcome"],
            "selected_probability": float(
                probabilities[action]
            ),
            "log_probability": log_prob.item(),
            "entropy": entropy
        }

        for i, name in enumerate(STATE_NAMES):

            transition[name] = float(state[i])
            transition[f"next_{name}"] = float(next_state[i])

        for i, name in enumerate(ACTIONS):

            transition[f"prob_{name}"] = float(
                probabilities[i]
            )

        episode_transitions.append(transition)

        state = next_state

    policy_loss, gradient_norm, returns = optimize_policy(
        log_probs,
        rewards
    )

    for i, transition in enumerate(episode_transitions):

        transition["discounted_return"] = float(returns[i])
        trajectory_logs.append(transition)

    outcome_counts[info["outcome"]] += 1

    training_logs.append({
        "episode": episode + 1,
        "total_reward": float(total_reward),
        "discounted_return": float(returns[0]),
        "conversion": int(info["conversion"]),
        "churn": int(info["churn"]),
        "outcome": info["outcome"],
        "steps": steps,
        "initial_budget": float(initial_state[2]),
        "policy_loss": policy_loss,
        "gradient_norm": gradient_norm,
        "average_entropy": float(np.mean(episode_entropies))
    })

    if (episode + 1) % 100 == 0:

        recent = pd.DataFrame(training_logs[-100:])

        print(
            f"Episode {episode + 1}/{EPISODES} | "
            f"Reward: {recent['total_reward'].mean():.2f} | "
            f"Conversion: {recent['conversion'].mean():.2%} | "
            f"Churn: {recent['churn'].mean():.2%} | "
            f"Entropy: {recent['average_entropy'].mean():.4f}"
        )

    if (episode + 1) % 1000 == 0:

        torch.save(
            model.state_dict(),
            RESULTS_DIR / "vpg_checkpoint.pth"
        )

        pd.DataFrame(training_logs).to_csv(
            RESULTS_DIR / "training_history.csv",
            index=False
        )


# ==========================================
# SAVE MODEL AND DATA
# ==========================================

torch.save(
    model.state_dict(),
    RESULTS_DIR / "vpg_v31_model.pth"
)

history = pd.DataFrame(training_logs)
trajectories = pd.DataFrame(trajectory_logs)

history.to_csv(
    RESULTS_DIR / "training_history.csv",
    index=False
)

trajectories.to_csv(
    RESULTS_DIR / "trajectories.csv",
    index=False
)

config = {
    "algorithm": "VPG",
    "variant": "REINFORCE",
    "environment": "SalesEnv V3.1",
    "seed": SEED,
    "episodes": EPISODES,
    "gamma": GAMMA,
    "learning_rate": LR,
    "max_gradient_norm": MAX_GRAD_NORM,
    "architecture": [6, 64, 64, 5],
    "state_dim": state_dim,
    "action_dim": action_dim,
    "training_seed_start": 1020000 + SEED,
    "optimizer": "Adam",
    "critic": False,
    "entropy_regularization": False,
    "return_normalization": False
}

with open(
    RESULTS_DIR / "config.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(config, f, indent=4)


# ==========================================
# TRAINING METRICS
# ==========================================

eligible = history[history["initial_budget"] >= 0.30]

last100 = history.tail(100)
last1000 = history.tail(1000)

metrics = {
    "Agent": "VPG",
    "Episodes": EPISODES,
    "Collected Transitions": len(trajectories),
    "Average Reward": float(history["total_reward"].mean()),
    "Reward Std": float(history["total_reward"].std()),
    "Maximum Reward": float(history["total_reward"].max()),
    "Minimum Reward": float(history["total_reward"].min()),
    "Conversion Rate": float(history["conversion"].mean() * 100),
    "Eligible Conversion Rate": float(
        eligible["conversion"].mean() * 100
        if not eligible.empty else 0
    ),
    "Churn Rate": float(history["churn"].mean() * 100),
    "Timeout Rate": outcome_counts["timeout"] / EPISODES * 100,
    "Qualified Disqualification":
        outcome_counts["qualified_disqualification"] / EPISODES * 100,
    "Unjustified Disqualification":
        outcome_counts["unjustified_disqualification"] / EPISODES * 100,
    "Average Steps": float(history["steps"].mean()),
    "Average Discounted Return": float(
        history["discounted_return"].mean()
    ),
    "Average Policy Loss": float(history["policy_loss"].mean()),
    "Average Gradient Norm": float(history["gradient_norm"].mean()),
    "Average Entropy": float(trajectories["entropy"].mean()),
    "Final 100 Average Reward": float(last100["total_reward"].mean()),
    "Final 100 Conversion Rate": float(last100["conversion"].mean() * 100),
    "Final 1000 Average Reward": float(last1000["total_reward"].mean()),
    "Final 1000 Conversion Rate": float(last1000["conversion"].mean() * 100)
}

with open(
    RESULTS_DIR / "training_metrics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metrics, f, indent=4)

pd.DataFrame([metrics]).to_csv(
    RESULTS_DIR / "training_metrics.csv",
    index=False
)


# ==========================================
# GENERATE CHARTS
# ==========================================

def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / filename,
        dpi=150
    )

    plt.close()


for column, title, filename, multiplier in [

    ("total_reward", "Training Reward", "training_rewards.png", 1),
    ("conversion", "Conversion Rate (%)", "conversion_rate.png", 100),
    ("churn", "Churn Rate (%)", "churn_rate.png", 100),
    ("policy_loss", "Policy Loss", "policy_loss.png", 1),
    ("gradient_norm", "Gradient Norm", "gradient_norm.png", 1),
    ("average_entropy", "Policy Entropy", "policy_entropy.png", 1),
    ("discounted_return", "Discounted Return", "discounted_returns.png", 1)

]:

    plt.figure(figsize=(12, 5))

    plt.plot(
        history["episode"],
        history[column].rolling(100).mean() * multiplier
    )

    plt.xlabel("Episode")
    plt.ylabel(title)
    plt.title(f"VPG - {title}")
    plt.grid(alpha=0.2)

    save_plot(filename)


distribution = (
    trajectories["action"]
    .value_counts(normalize=True)
    .reindex(ACTIONS, fill_value=0) * 100
)

plt.figure(figsize=(10, 5))

bars = plt.bar(
    distribution.index,
    distribution.values
)

plt.bar_label(bars, fmt="%.2f%%")
plt.ylabel("Frequency (%)")
plt.title("VPG - Action Distribution")

save_plot("action_distribution.png")


trajectories["block"] = (
    (trajectories["episode"] - 1) // 500
)

evolution = pd.crosstab(
    trajectories["block"],
    trajectories["action"],
    normalize="index"
).reindex(columns=ACTIONS, fill_value=0) * 100

evolution.index = (evolution.index + 1) * 500

evolution.to_csv(
    RESULTS_DIR / "action_evolution.csv"
)

evolution.plot(
    kind="area",
    stacked=True,
    figsize=(12, 6)
)

plt.xlabel("Episode")
plt.ylabel("Frequency (%)")
plt.title("VPG - Action Evolution")

save_plot("action_evolution.png")


history[["episode", "average_entropy"]].rename(
    columns={"average_entropy": "entropy"}
).to_csv(
    RESULTS_DIR / "entropy_history.csv",
    index=False
)


# ==========================================
# PRINT SUMMARY
# ==========================================

print("\n===== VPG V3.1 TRAINING SUMMARY =====")

for key, value in metrics.items():

    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")

print("\n===== OUTCOME DISTRIBUTION =====")

for outcome, count in outcome_counts.items():

    print(f"{outcome}: {count} ({count / EPISODES:.2%})")

print("\n===== ACTION DISTRIBUTION =====")

total_actions = sum(action_counts.values())

for action in ACTIONS:

    count = action_counts[action]

    print(f"{action}: {count} ({count / total_actions:.2%})")

env.close()

print("\nVPG training completed successfully!")
print("Results saved in:", RESULTS_DIR)
