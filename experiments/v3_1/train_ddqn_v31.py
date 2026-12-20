import random
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from pathlib import Path
from collections import Counter

from experiments.v3_1.sales_env_v31 import SalesEnvV31
from experiments.v3_1.dqn_v31 import DQN
from experiments.common.replay_buffer import ReplayBuffer


# ==========================================
# CONFIGURATION
# ==========================================

SEED = 42

EPISODES = 10000
GAMMA = 0.99
LR = 0.001

BATCH_SIZE = 64

EPSILON_START = 1.0
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.9995

BUFFER_CAPACITY = 50000
TARGET_UPDATE = 10

RESULTS_DIR = (
    Path(__file__).resolve().parent
    / "results"
    / "ddqn"
    / "training"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

STATE_NAMES = [
    "engagement",
    "interest",
    "budget",
    "readiness",
    "fatigue",
    "remaining_time"
]


# ==========================================
# REPRODUCIBILITY
# ==========================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(1)


# ==========================================
# INITIALIZATION
# ==========================================

env = SalesEnvV31()

env.action_space.seed(SEED)

state_dim = int(env.observation_space.shape[0])
action_dim = int(env.action_space.n)

policy_net = DQN(state_dim, action_dim)
target_net = DQN(state_dim, action_dim)

target_net.load_state_dict(
    policy_net.state_dict()
)

target_net.eval()
target_net.requires_grad_(False)

optimizer = optim.Adam(
    policy_net.parameters(),
    lr=LR
)

criterion = nn.SmoothL1Loss()

memory = ReplayBuffer(BUFFER_CAPACITY)

epsilon = EPSILON_START

training_logs = []
trajectory_logs = []

action_counts = Counter()
outcome_counts = Counter()


# ==========================================
# EPSILON-GREEDY POLICY
# ==========================================

def select_action(state, epsilon):

    if random.random() < epsilon:

        return env.action_space.sample()

    with torch.no_grad():

        state_tensor = torch.tensor(
            state,
            dtype=torch.float32
        )

        q_values = policy_net(state_tensor)

        return q_values.argmax().item()


# ==========================================
# OPTIMIZATION
# ==========================================

def optimize_model():

    if len(memory) < BATCH_SIZE:
        return None

    batch = memory.sample(BATCH_SIZE)

    states, actions, rewards, next_states, dones = zip(*batch)

    states = torch.tensor(
        np.array(states),
        dtype=torch.float32
    )

    actions = torch.tensor(
        actions,
        dtype=torch.long
    ).unsqueeze(1)

    rewards = torch.tensor(
        rewards,
        dtype=torch.float32
    )

    next_states = torch.tensor(
        np.array(next_states),
        dtype=torch.float32
    )

    dones = torch.tensor(
        dones,
        dtype=torch.float32
    )

    # Q-values predicted by policy network
    current_q = policy_net(states).gather(
        1, actions
    ).squeeze(1)

    # Bellman target
    with torch.no_grad():

        best_next_actions = policy_net(
            next_states
        ).argmax(dim=1, keepdim=True)

        next_q = target_net(
            next_states
        ).gather(1, best_next_actions).squeeze(1)

        targets = (
            rewards
            + GAMMA * next_q * (1 - dones)
        )

    # Huber loss
    loss = criterion(
        current_q,
        targets
    )

    # Backpropagation
    optimizer.zero_grad()

    loss.backward()

    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(
        policy_net.parameters(),
        max_norm=10.0
    )

    optimizer.step()

    return loss.item()


# ==========================================
# TRAINING LOOP
# ==========================================

print("Starting DDQN V3.1 Training...\n")

for episode in range(EPISODES):

    state, _ = env.reset(
        seed=100000 + SEED + episode
    )

    initial_state = state.copy()

    done = False

    total_reward = 0.0
    steps = 0

    episode_losses = []

    while not done:

        # Action selection
        action = select_action(
            state,
            epsilon
        )

        # Environment transition
        next_state, reward, terminated, truncated, info = (
            env.step(action)
        )

        done = terminated or truncated

        # Experience Replay
        memory.push(
            state.copy(),
            action,
            reward,
            next_state.copy(),
            terminated
        )

        # Optimization
        loss = optimize_model()

        if loss is not None:
            episode_losses.append(loss)

        steps += 1

        total_reward += reward

        action_counts[info["action"]] += 1

        # Save trajectory
        transition = {
            "episode": episode + 1,
            "step": steps,
            "action": info["action"],
            "reaction": info["reaction"],
            "reward": reward,
            "outcome": info["outcome"],
            "epsilon": epsilon
        }

        for i, name in enumerate(STATE_NAMES):

            transition[name] = float(state[i])

            transition[f"next_{name}"] = float(
                next_state[i]
            )

        trajectory_logs.append(transition)

        state = next_state

    # ======================================
    # END OF EPISODE
    # ======================================

    outcome = info["outcome"]

    outcome_counts[outcome] += 1

    training_logs.append({

        "episode": episode + 1,

        "total_reward": total_reward,

        "conversion": int(info["conversion"]),

        "churn": int(info["churn"]),

        "outcome": outcome,

        "steps": steps,

        "epsilon": epsilon,

        "initial_budget": float(initial_state[2]),

        "average_loss": (
            np.mean(episode_losses)
            if episode_losses else None
        )

    })

    # Epsilon decay
    epsilon = max(
        EPSILON_MIN,
        epsilon * EPSILON_DECAY
    )

    # Target network synchronization
    if (episode + 1) % TARGET_UPDATE == 0:

        target_net.load_state_dict(
            policy_net.state_dict()
        )

    # Monitoring
    if (episode + 1) % 100 == 0:

        recent = pd.DataFrame(
            training_logs[-100:]
        )

        print(
            f"Episode {episode + 1}/{EPISODES} | "
            f"Reward: {recent['total_reward'].mean():.2f} | "
            f"Conversion: {recent['conversion'].mean():.2%} | "
            f"Churn: {recent['churn'].mean():.2%} | "
            f"Epsilon: {epsilon:.3f}"
        )

    # Periodic checkpoint
    if (episode + 1) % 1000 == 0:

        torch.save(
            policy_net.state_dict(),
            RESULTS_DIR / "ddqn_checkpoint.pth"
        )


# ==========================================
# SAVE TRAINED MODEL
# ==========================================

torch.save(
    policy_net.state_dict(),
    RESULTS_DIR / "ddqn_v31_model.pth"
)


# ==========================================
# SAVE DATA
# ==========================================

training_df = pd.DataFrame(training_logs)

trajectory_df = pd.DataFrame(trajectory_logs)

training_df.to_csv(
    RESULTS_DIR / "training_history.csv",
    index=False
)

trajectory_df.to_csv(
    RESULTS_DIR / "trajectories.csv",
    index=False
)


# ==========================================
# SAVE CONFIGURATION
# ==========================================

config = {
    "algorithm": "DDQN",
    "environment": "SalesEnv V3.1",
    "seed": SEED,
    "episodes": EPISODES,
    "gamma": GAMMA,
    "learning_rate": LR,
    "batch_size": BATCH_SIZE,
    "epsilon_start": EPSILON_START,
    "epsilon_min": EPSILON_MIN,
    "epsilon_decay": EPSILON_DECAY,
    "buffer_capacity": BUFFER_CAPACITY,
    "target_update": TARGET_UPDATE,
    "state_dim": state_dim,
    "action_dim": action_dim,
    "architecture": [6, 64, 64, 5],
    "training_seed_start": 100000 + SEED
}

with open(
    RESULTS_DIR / "config.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        config,
        file,
        indent=4
    )


# ==========================================
# TRAINING SUMMARY
# ==========================================

eligible = training_df[
    training_df["initial_budget"] >= 0.30
]

recent = training_df.tail(100)
last1000 = training_df.tail(1000)

metrics = {

    "Agent": "DDQN",

    "Episodes": EPISODES,
    "Collected Transitions": int(len(trajectory_df)),
    "Reward Std": float(training_df["total_reward"].std()),
    "Maximum Reward": float(training_df["total_reward"].max()),
    "Minimum Reward": float(training_df["total_reward"].min()),
    "Timeout Rate": float(outcome_counts["timeout"] / EPISODES * 100),
    "Qualified Disqualification": float(outcome_counts["qualified_disqualification"] / EPISODES * 100),
    "Unjustified Disqualification": float(outcome_counts["unjustified_disqualification"] / EPISODES * 100),
    "Final 1000 Average Reward": float(last1000["total_reward"].mean()),
    "Final 1000 Conversion Rate": float(last1000["conversion"].mean() * 100),
    "Final Epsilon": float(epsilon),

    "Average Reward": float(
        training_df["total_reward"].mean()
    ),

    "Conversion Rate": float(
        training_df["conversion"].mean() * 100
    ),

    "Eligible Conversion Rate": float(
        eligible["conversion"].mean() * 100
        if not eligible.empty else 0.0
    ),

    "Churn Rate": float(
        training_df["churn"].mean() * 100
    ),

    "Average Steps": float(
        training_df["steps"].mean()
    ),

    "Final 100 Average Reward": float(
        recent["total_reward"].mean()
    ),

    "Final 100 Conversion Rate": float(
        recent["conversion"].mean() * 100
    )
}

with open(
    RESULTS_DIR / "training_metrics.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )

pd.DataFrame([metrics]).to_csv(RESULTS_DIR / "training_metrics.csv", index=False)

print("\n===== DDQN V3.1 TRAINING SUMMARY =====")

for key, value in metrics.items():

    if isinstance(value, float):
        print(f"{key}: {value:.2f}")
    else:
        print(f"{key}: {value}")

print("\n===== OUTCOME DISTRIBUTION =====")

for outcome, count in outcome_counts.items():

    print(
        f"{outcome}: {count} "
        f"({count / EPISODES:.2%})"
    )

print("\n===== ACTION DISTRIBUTION =====")

total_actions = sum(action_counts.values())

for action, count in action_counts.items():

    print(
        f"{action}: {count} "
        f"({count / total_actions:.2%})"
    )


# ==========================================
# PLOT 1: TRAINING REWARD
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(
    training_df["episode"],
    training_df["total_reward"],
    alpha=0.25,
    label="Episode Reward"
)

plt.plot(
    training_df["episode"],
    training_df["total_reward"].rolling(100).mean(),
    label="Moving Average (100)"
)

plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("SmartSales - DDQN V3.1 Training")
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

plt.figure(figsize=(12, 5))

plt.plot(
    training_df["episode"],
    training_df["conversion"].rolling(100).mean() * 100,
    label="Training Conversion Rate"
)

plt.axhline(
    47.50,
    linestyle="--",
    label="Rule-Based Evaluation Reference"
)

plt.xlabel("Episode")
plt.ylabel("Conversion Rate (%)")
plt.title("DDQN V3.1 - Conversion Rate")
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

plt.figure(figsize=(12, 5))

plt.plot(
    training_df["episode"],
    training_df["average_loss"].rolling(100).mean()
)

plt.xlabel("Episode")
plt.ylabel("Huber Loss")
plt.title("DDQN V3.1 - Training Loss")
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "training_loss.png",
    dpi=150
)

plt.close()


# ==========================================
# PLOT 4: ACTION DISTRIBUTION
# ==========================================

action_names = list(
    env.ACTIONS.values()
)

plt.figure(figsize=(9, 5))

plt.bar(
    action_names,
    [
        action_counts[a] / total_actions * 100
        for a in action_names
    ]
)

plt.ylabel("Frequency (%)")
plt.title("DDQN V3.1 - Training Action Distribution")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "action_distribution.png",
    dpi=150
)

plt.close()


# ==========================================
# PLOT 5: OUTCOME DISTRIBUTION
# ==========================================

outcome_names = [
    "conversion",
    "churn",
    "timeout",
    "qualified_disqualification",
    "unjustified_disqualification"
]

plt.figure(figsize=(12, 6))

plt.bar(
    outcome_names,
    [
        outcome_counts[o] / EPISODES * 100
        for o in outcome_names
    ]
)

plt.xticks(
    rotation=20,
    ha="right"
)

plt.ylabel("Percentage (%)")
plt.title("DDQN V3.1 - Training Outcomes")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "outcome_distribution.png",
    dpi=150
)

plt.close()


env.close()

print("\nTraining completed successfully!")
print(f"All results saved in: {RESULTS_DIR}")
