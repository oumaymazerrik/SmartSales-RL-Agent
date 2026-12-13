import random
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from pathlib import Path
from collections import Counter

from experiments.v3_1.sales_env_v31 import SalesEnvV31
from experiments.v3_1.ppo_v31 import ActorCritic


# ==========================================
# CONFIGURATION
# ==========================================

SEED = 2026
EPISODES = 10000

GAMMA = 0.99
GAE_LAMBDA = 0.95

LR = 0.0003
CLIP_EPSILON = 0.2

ROLLOUT_SIZE = 2048
MINIBATCH_SIZE = 64
UPDATE_EPOCHS = 10

VALUE_COEF = 0.5
ENTROPY_COEF = 0.01
MAX_GRAD_NORM = 0.5

RESULTS_DIR = (
    Path(__file__).resolve().parent
    / "results" / "ppo" / "training"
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

model = ActorCritic(state_dim, action_dim)
model.train()

optimizer = torch.optim.Adam(
    model.parameters(), lr=LR
)

training_logs = []
trajectory_logs = []
optimization_logs = []

action_counts = Counter()
outcome_counts = Counter()

total_transitions = 0
update_count = 0


# ==========================================
# ROLLOUT BUFFER
# ==========================================

class RolloutBuffer:

    def __init__(self):
        self.clear()

    def clear(self):

        self.states = []
        self.actions = []
        self.rewards = []
        self.terminated = []
        self.dones = []
        self.values = []
        self.next_values = []
        self.log_probs = []

    def add(
        self, state, action, reward,
        terminated, done, value,
        next_value, log_prob
    ):

        self.states.append(state.copy())
        self.actions.append(action)
        self.rewards.append(float(reward))
        self.terminated.append(float(terminated))
        self.dones.append(float(done))
        self.values.append(float(value))
        self.next_values.append(float(next_value))
        self.log_probs.append(float(log_prob))

    def __len__(self):
        return len(self.rewards)


buffer = RolloutBuffer()


# ==========================================
# GENERALIZED ADVANTAGE ESTIMATION
# ==========================================

def compute_gae(buffer):

    advantages = np.zeros(
        len(buffer), dtype=np.float32
    )

    gae = 0.0

    for t in reversed(range(len(buffer))):

        bootstrap_mask = 1.0 - buffer.terminated[t]
        continuation_mask = 1.0 - buffer.dones[t]

        delta = (
            buffer.rewards[t]
            + GAMMA * buffer.next_values[t]
            * bootstrap_mask
            - buffer.values[t]
        )

        gae = (
            delta
            + GAMMA * GAE_LAMBDA
            * continuation_mask * gae
        )

        advantages[t] = gae

    values = np.asarray(
        buffer.values, dtype=np.float32
    )

    returns = advantages + values

    return advantages, returns


# ==========================================
# PPO OPTIMIZATION
# ==========================================

def optimize_ppo(buffer):

    global update_count

    if len(buffer) == 0:
        return

    rollout_length = len(buffer)

    advantages, returns = compute_gae(buffer)

    states = torch.tensor(
        np.asarray(buffer.states),
        dtype=torch.float32
    )

    actions = torch.tensor(
        buffer.actions, dtype=torch.long
    )

    old_log_probs = torch.tensor(
        buffer.log_probs, dtype=torch.float32
    )

    advantages = torch.tensor(
        advantages, dtype=torch.float32
    )

    returns = torch.tensor(
        returns, dtype=torch.float32
    )

    raw_advantage_mean = advantages.mean().item()

    raw_advantage_std = advantages.std(
        unbiased=False
    ).item()

    if rollout_length > 1:

        advantages = (
            advantages - advantages.mean()
        ) / (
            advantages.std(unbiased=False) + 1e-8
        )

    batch_metrics = []

    for epoch in range(UPDATE_EPOCHS):

        indices = torch.randperm(rollout_length)

        for start in range(
            0, rollout_length, MINIBATCH_SIZE
        ):

            idx = indices[
                start:start + MINIBATCH_SIZE
            ]

            new_log_probs, values, entropy = (
                model.evaluate_actions(
                    states[idx],
                    actions[idx]
                )
            )

            log_ratio = (
                new_log_probs - old_log_probs[idx]
            )

            ratio = torch.exp(log_ratio)

            surrogate1 = ratio * advantages[idx]

            surrogate2 = (
                torch.clamp(
                    ratio,
                    1.0 - CLIP_EPSILON,
                    1.0 + CLIP_EPSILON
                ) * advantages[idx]
            )

            actor_loss = -torch.min(
                surrogate1, surrogate2
            ).mean()

            critic_loss = F.mse_loss(
                values, returns[idx]
            )

            entropy_bonus = entropy.mean()

            loss = (
                actor_loss
                + VALUE_COEF * critic_loss
                - ENTROPY_COEF * entropy_bonus
            )

            optimizer.zero_grad()
            loss.backward()

            grad_norm = (
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    MAX_GRAD_NORM
                )
            )

            optimizer.step()

            with torch.no_grad():

                approximate_kl = (
                    (ratio - 1.0) - log_ratio
                ).mean()

                clip_fraction = (
                    (ratio - 1.0).abs()
                    > CLIP_EPSILON
                ).float().mean()

            batch_metrics.append({
                "actor_loss": actor_loss.item(),
                "critic_loss": critic_loss.item(),
                "total_loss": loss.item(),
                "entropy": entropy_bonus.item(),
                "approximate_kl": approximate_kl.item(),
                "clip_fraction": clip_fraction.item(),
                "gradient_norm": float(grad_norm),
                "mean_ratio": ratio.mean().item()
            })

    update_count += 1

    update_metrics = (
        pd.DataFrame(batch_metrics)
        .mean().to_dict()
    )

    update_metrics.update({
        "update": update_count,
        "total_transitions": total_transitions,
        "rollout_size": rollout_length,
        "raw_advantage_mean": raw_advantage_mean,
        "raw_advantage_std": raw_advantage_std
    })

    optimization_logs.append(update_metrics)

    buffer.clear()


# ==========================================
# TRAINING LOOP
# ==========================================

print("Starting PPO V3.1 Training...")

for episode in range(EPISODES):

    state, _ = env.reset(
        seed=1080000 + SEED + episode
    )

    initial_state = state.copy()

    done = False
    steps = 0
    total_reward = 0.0

    episode_entropies = []

    while not done:

        state_tensor = torch.as_tensor(
            state, dtype=torch.float32
        )

        with torch.no_grad():

            probabilities, _ = model(state_tensor)

            probabilities = probabilities.numpy()

            entropy = float(
                -np.sum(
                    probabilities
                    * np.log(
                        np.clip(probabilities, 1e-12, 1.0)
                    )
                )
            )

        action, old_log_prob, value = (
            model.select_action(state)
        )

        next_state, reward, terminated, truncated, info = (
            env.step(action)
        )

        done = terminated or truncated

        with torch.no_grad():

            if terminated:

                next_value = 0.0

            else:

                _, predicted_next_value = model(
                    torch.as_tensor(
                        next_state,
                        dtype=torch.float32
                    )
                )

                next_value = predicted_next_value.item()

        buffer.add(
            state, action, reward,
            terminated, done, value,
            next_value, old_log_prob
        )

        steps += 1
        total_transitions += 1
        total_reward += reward

        episode_entropies.append(entropy)

        action_counts[info["action"]] += 1

        transition = {
            "episode": episode + 1,
            "seed": 1080000 + SEED + episode,
            "step": steps,
            "action": info["action"],
            "reaction": info["reaction"],
            "reward": float(reward),
            "outcome": info["outcome"],
            "state_value": float(value),
            "next_state_value": float(next_value),
            "old_log_probability": float(old_log_prob),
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

        trajectory_logs.append(transition)

        state = next_state

        if len(buffer) >= ROLLOUT_SIZE:

            optimize_ppo(buffer)

    outcome = info["outcome"]
    outcome_counts[outcome] += 1

    training_logs.append({
        "episode": episode + 1,
        "total_reward": float(total_reward),
        "conversion": int(info["conversion"]),
        "churn": int(info["churn"]),
        "outcome": outcome,
        "steps": steps,
        "initial_budget": float(initial_state[2]),
        "average_entropy": float(
            np.mean(episode_entropies)
        ),
        "total_transitions": total_transitions,
        "ppo_updates": update_count
    })

    if (episode + 1) % 100 == 0:

        recent = pd.DataFrame(training_logs[-100:])

        print(
            f"Episode {episode + 1}/{EPISODES} | "
            f"Reward: {recent['total_reward'].mean():.2f} | "
            f"Conversion: {recent['conversion'].mean():.2%} | "
            f"Churn: {recent['churn'].mean():.2%} | "
            f"Entropy: {recent['average_entropy'].mean():.4f} | "
            f"Updates: {update_count}"
        )

    if (episode + 1) % 1000 == 0:

        torch.save(
            model.state_dict(),
            RESULTS_DIR / "ppo_checkpoint.pth"
        )

        pd.DataFrame(training_logs).to_csv(
            RESULTS_DIR / "training_history.csv",
            index=False
        )

        pd.DataFrame(optimization_logs).to_csv(
            RESULTS_DIR / "optimization_history.csv",
            index=False
        )


# ==========================================
# FINAL UPDATE
# ==========================================

if len(buffer) > 0:

    optimize_ppo(buffer)


# ==========================================
# SAVE MODEL AND RESULTS
# ==========================================

torch.save(
    model.state_dict(),
    RESULTS_DIR / "ppo_v31_model.pth"
)

history = pd.DataFrame(training_logs)
trajectories = pd.DataFrame(trajectory_logs)
optimization = pd.DataFrame(optimization_logs)

history.to_csv(
    RESULTS_DIR / "training_history.csv",
    index=False
)

trajectories.to_csv(
    RESULTS_DIR / "trajectories.csv",
    index=False
)

optimization.to_csv(
    RESULTS_DIR / "optimization_history.csv",
    index=False
)

config = {
    "algorithm": "PPO",
    "variant": "PPO-Clip",
    "environment": "SalesEnv V3.1",
    "seed": SEED,
    "episodes": EPISODES,
    "gamma": GAMMA,
    "gae_lambda": GAE_LAMBDA,
    "learning_rate": LR,
    "clip_epsilon": CLIP_EPSILON,
    "rollout_size": ROLLOUT_SIZE,
    "minibatch_size": MINIBATCH_SIZE,
    "update_epochs": UPDATE_EPOCHS,
    "value_coefficient": VALUE_COEF,
    "entropy_coefficient": ENTROPY_COEF,
    "max_gradient_norm": MAX_GRAD_NORM,
    "advantage_normalization": True,
    "state_dim": state_dim,
    "action_dim": action_dim,
    "actor_architecture": [6, 64, 64, 5],
    "critic_architecture": [6, 64, 64, 1],
    "training_seed_start": 1080000 + SEED,
    "optimizer": "Adam"
}

with open(
    RESULTS_DIR / "config.json",
    "w", encoding="utf-8"
) as f:

    json.dump(config, f, indent=4)


# ==========================================
# TRAINING METRICS
# ==========================================

eligible = history[history["initial_budget"] >= 0.30]

last100 = history.tail(100)
last1000 = history.tail(1000)

metrics = {
    "Agent": "PPO",
    "Episodes": EPISODES,
    "Collected Transitions": total_transitions,
    "PPO Updates": update_count,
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
    "Timeout Rate":
        outcome_counts["timeout"] / EPISODES * 100,
    "Qualified Disqualification":
        outcome_counts["qualified_disqualification"] / EPISODES * 100,
    "Unjustified Disqualification":
        outcome_counts["unjustified_disqualification"] / EPISODES * 100,
    "Average Steps": float(history["steps"].mean()),
    "Average Entropy": float(trajectories["entropy"].mean()),
    "Average Actor Loss": float(optimization["actor_loss"].mean()),
    "Average Critic Loss": float(optimization["critic_loss"].mean()),
    "Average Approximate KL": float(
        optimization["approximate_kl"].mean()
    ),
    "Average Clip Fraction": float(
        optimization["clip_fraction"].mean()
    ),
    "Final 100 Average Reward": float(last100["total_reward"].mean()),
    "Final 100 Conversion Rate": float(last100["conversion"].mean() * 100),
    "Final 1000 Average Reward": float(last1000["total_reward"].mean()),
    "Final 1000 Conversion Rate": float(last1000["conversion"].mean() * 100),
    "Final 1000 Average Entropy": float(last1000["average_entropy"].mean())
}

with open(
    RESULTS_DIR / "training_metrics.json",
    "w", encoding="utf-8"
) as f:

    json.dump(metrics, f, indent=4)

pd.DataFrame([metrics]).to_csv(
    RESULTS_DIR / "training_metrics.csv",
    index=False
)


# ==========================================
# TRAINING CHARTS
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
    ("average_entropy", "Policy Entropy", "policy_entropy.png", 1),
    ("steps", "Episode Length", "episode_length.png", 1)

]:

    plt.figure(figsize=(12, 5))

    plt.plot(
        history["episode"],
        history[column].rolling(100).mean() * multiplier
    )

    plt.xlabel("Episode")
    plt.ylabel(title)
    plt.title(f"PPO - {title}")
    plt.grid(alpha=0.2)

    save_plot(filename)


# ==========================================
# OPTIMIZATION CHARTS
# ==========================================

for column in [
    "actor_loss",
    "critic_loss",
    "total_loss",
    "entropy",
    "approximate_kl",
    "clip_fraction",
    "gradient_norm",
    "mean_ratio",
    "raw_advantage_std"
]:

    plt.figure(figsize=(10, 5))

    plt.plot(
        optimization["update"],
        optimization[column],
        marker="o"
    )

    if column == "gradient_norm":
        plt.axhline(MAX_GRAD_NORM, linestyle="--")

    if column == "mean_ratio":
        plt.axhline(1.0, linestyle="--")

    plt.xlabel("PPO Update")
    plt.ylabel(column)
    plt.title(f"PPO - {column}")
    plt.grid(alpha=0.2)

    save_plot(f"{column}.png")


# ==========================================
# ACTION DISTRIBUTION
# ==========================================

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
plt.title("PPO - Action Distribution")

save_plot("action_distribution.png")


# ==========================================
# ACTION EVOLUTION
# ==========================================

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
plt.title("PPO - Action Strategy Evolution")

save_plot("action_evolution.png")


# ==========================================
# OUTCOME DISTRIBUTION
# ==========================================

outcomes = history["outcome"].value_counts()

plt.figure(figsize=(10, 7))

plt.pie(
    outcomes.values,
    labels=outcomes.index,
    autopct="%1.1f%%"
)

plt.title("PPO - Commercial Outcomes")

save_plot("outcome_distribution.png")


# ==========================================
# VPG VS PPO ENTROPY
# ==========================================

vpg_path = (
    RESULTS_DIR.parent.parent
    / "vpg" / "training"
    / "entropy_history.csv"
)

if vpg_path.exists():

    vpg_entropy = pd.read_csv(vpg_path)

    plt.figure(figsize=(12, 5))

    plt.plot(
        history["episode"],
        history["average_entropy"].rolling(100).mean(),
        label="PPO"
    )

    plt.plot(
        vpg_entropy["episode"],
        vpg_entropy["entropy"].rolling(100).mean(),
        label="VPG"
    )

    plt.axhline(
        np.log(len(ACTIONS)),
        linestyle="--",
        label="Maximum entropy"
    )

    plt.xlabel("Episode")
    plt.ylabel("Entropy")
    plt.title("PPO vs VPG - Policy Entropy")
    plt.legend()

    save_plot("entropy_vpg_comparison.png")


# ==========================================
# PRINT RESULTS
# ==========================================

print("\n===== PPO TRAINING SUMMARY =====")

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

print("\n===== FINAL PPO UPDATE =====")

print(
    optimization.tail(1)
    .round(4).to_string(index=False)
)

env.close()

print("\nPPO training completed successfully!")
print("Results saved in:", RESULTS_DIR)
