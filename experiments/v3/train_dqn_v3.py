
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from pathlib import Path
from collections import Counter

from experiments.v3.sales_env_v3 import SalesEnvV3
from experiments.v3.dqn_v3 import DQN
from experiments.common.replay_buffer import ReplayBuffer


# ==========================================
# CONFIGURATION
# ==========================================

SEED = 42

EPISODES = 5000
GAMMA = 0.99
LR = 0.001

BATCH_SIZE = 64

EPSILON = 1.0
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.998

BUFFER_CAPACITY = 50000
TARGET_UPDATE = 10

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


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

env = SalesEnvV3()
env.action_space.seed(SEED)

policy_net = DQN(
    state_dim=6,
    action_dim=5
)

target_net = DQN(
    state_dim=6,
    action_dim=5
)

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

rewards_history = []
loss_history = []
conversions = []
outcomes = []
episode_lengths = []

training_logs = []
trajectory_logs = []

action_counts = Counter()


# ==========================================
# EPSILON-GREEDY
# ==========================================

def select_action(state, epsilon):

    # Exploration
    if random.random() < epsilon:

        return env.action_space.sample()

    # Exploitation
    with torch.no_grad():

        state_tensor = torch.tensor(
            state,
            dtype=torch.float32
        )

        q_values = policy_net(state_tensor)

        return q_values.argmax().item()


# ==========================================
# DQN OPTIMIZATION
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

    # Current Q-values
    q_values = policy_net(states).gather(
        1, actions
    ).squeeze(1)

    # Bellman targets
    with torch.no_grad():

        next_q_values = target_net(
            next_states
        ).max(1).values

        targets = (
            rewards
            + GAMMA * next_q_values * (1 - dones)
        )

    # Huber Loss
    loss = criterion(
        q_values,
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

    loss_history.append(loss.item())

    return loss.item()


# ==========================================
# TRAINING LOOP
# ==========================================

print("Starting DQN V3 Training...\n")

for episode in range(EPISODES):

    state, _ = env.reset(
        seed=SEED + episode
    )

    done = False
    total_reward = 0.0
    steps = 0

    episode_losses = []

    while not done:

        # Select action
        action = select_action(
            state,
            EPSILON
        )

        # Environment transition
        next_state, reward, terminated, truncated, info = (
            env.step(action)
        )

        done = terminated or truncated

        # Store transition
        memory.push(
            state.copy(),
            action,
            reward,
            next_state.copy(),
            terminated
        )

        # Save trajectory
        trajectory_logs.append({

            "episode": episode + 1,
            "step": steps + 1,

            "engagement": float(state[0]),
            "interest": float(state[1]),
            "budget": float(state[2]),
            "readiness": float(state[3]),
            "fatigue": float(state[4]),
            "remaining_time": float(state[5]),

            "action": info["action"],
            "reaction": info["reaction"],
            "reward": reward,

            "next_engagement": float(next_state[0]),
            "next_interest": float(next_state[1]),
            "next_budget": float(next_state[2]),
            "next_readiness": float(next_state[3]),
            "next_fatigue": float(next_state[4]),
            "next_remaining_time": float(next_state[5]),

            "outcome": info["outcome"]
        })

        # Train the neural network
        loss = optimize_model()

        if loss is not None:
            episode_losses.append(loss)

        # Update statistics
        action_counts[info["action"]] += 1

        state = next_state

        total_reward += reward

        steps += 1

    # ======================================
    # END OF EPISODE
    # ======================================

    conversion = int(info["conversion"])

    outcome = info["outcome"]

    rewards_history.append(total_reward)
    conversions.append(conversion)
    outcomes.append(outcome)
    episode_lengths.append(steps)

    training_logs.append({

        "episode": episode + 1,
        "total_reward": total_reward,
        "conversion": conversion,
        "outcome": outcome,
        "steps": steps,
        "epsilon": EPSILON,

        "average_loss": (
            np.mean(episode_losses)
            if episode_losses else None
        )
    })

    # Epsilon decay
    EPSILON = max(
        EPSILON_MIN,
        EPSILON * EPSILON_DECAY
    )

    # Update target network
    if (episode + 1) % TARGET_UPDATE == 0:

        target_net.load_state_dict(
            policy_net.state_dict()
        )

    # Training monitoring
    if (episode + 1) % 100 == 0:

        recent_outcomes = outcomes[-100:]

        print(
            f"Episode {episode + 1}/{EPISODES} | "
            f"Reward: {np.mean(rewards_history[-100:]):.2f} | "
            f"Conversion: {np.mean(conversions[-100:]):.2%} | "
            f"Churn: {recent_outcomes.count('churn')}% | "
            f"Epsilon: {EPSILON:.3f}"
        )


# ==========================================
# SAVE MODEL AND RESULTS
# ==========================================

torch.save(
    policy_net.state_dict(),
    RESULTS_DIR / "dqn_v3_model.pth"
)

training_df = pd.DataFrame(training_logs)

training_df.to_csv(
    RESULTS_DIR / "training_history.csv",
    index=False
)

trajectory_df = pd.DataFrame(trajectory_logs)

trajectory_df.to_csv(
    RESULTS_DIR / "trajectories.csv",
    index=False
)


# ==========================================
# TRAINING SUMMARY
# ==========================================

print("\n===== DQN V3 TRAINING SUMMARY =====")

print(f"Episodes: {EPISODES}")

print(
    f"Average Reward: "
    f"{np.mean(rewards_history):.2f}"
)

print(
    f"Conversion Rate: "
    f"{np.mean(conversions):.2%}"
)

print(
    f"Average Steps: "
    f"{np.mean(episode_lengths):.2f}"
)

print("\n===== FINAL 100 EPISODES =====")

print(
    f"Average Reward: "
    f"{np.mean(rewards_history[-100:]):.2f}"
)

print(
    f"Conversion Rate: "
    f"{np.mean(conversions[-100:]):.2%}"
)

print("\n===== OUTCOME DISTRIBUTION =====")

for outcome, count in Counter(outcomes).items():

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
# TRAINING VISUALIZATION
# ==========================================

training_df["reward_ma100"] = (
    training_df["total_reward"]
    .rolling(100)
    .mean()
)

training_df["conversion_ma100"] = (
    training_df["conversion"]
    .rolling(100)
    .mean()
)


# Reward curve

plt.figure(figsize=(12, 5))

plt.plot(
    training_df["episode"],
    training_df["total_reward"],
    alpha=0.3,
    label="Episode Reward"
)

plt.plot(
    training_df["episode"],
    training_df["reward_ma100"],
    label="Moving Average (100)"
)

plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("SmartSales - DQN V3 Training")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "training_rewards.png",
    dpi=150
)

plt.close()


# Conversion rate

plt.figure(figsize=(12, 5))

plt.plot(
    training_df["episode"],
    training_df["conversion_ma100"] * 100
)

plt.xlabel("Episode")
plt.ylabel("Conversion Rate (%)")
plt.title("DQN V3 - Conversion Rate")
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "conversion_rate.png",
    dpi=150
)

plt.close()


# Loss curve

plt.figure(figsize=(12, 5))

plt.plot(
    training_df["episode"],
    training_df["average_loss"].rolling(100).mean()
)

plt.xlabel("Episode")
plt.ylabel("Huber Loss")
plt.title("DQN V3 - Training Loss")
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "training_loss.png",
    dpi=150
)

plt.close()


# Action distribution

plt.figure(figsize=(8, 5))

action_names = list(env.ACTIONS.values())

plt.bar(
    action_names,
    [action_counts[a] for a in action_names]
)

plt.xlabel("Action")
plt.ylabel("Frequency")
plt.title("DQN V3 - Training Action Distribution")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "action_distribution.png",
    dpi=150
)

plt.close()


# Outcome distribution

plt.figure(figsize=(10, 5))

outcome_counts = Counter(outcomes)

plt.bar(
    list(outcome_counts.keys()),
    list(outcome_counts.values())
)

plt.xticks(rotation=20, ha="right")
plt.ylabel("Frequency")
plt.title("DQN V3 - Training Outcomes")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "outcome_distribution.png",
    dpi=150
)

plt.close()


env.close()

print("\nTraining completed successfully!")
print("All results saved in results_v3/")


