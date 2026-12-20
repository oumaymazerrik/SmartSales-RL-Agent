import torch
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

from experiments.v1.sales_env import SalesEnv
from experiments.v1.dqn import DQN


EPISODES = 1000
ACTIONS = ["Email", "Call", "Demo", "Wait"]

env = SalesEnv()

model = DQN()
model.load_state_dict(
    torch.load("experiments/v1/results/dqn_model.pth", weights_only=True)
)
model.eval()

rewards = []
conversions = []
episode_lengths = []
action_counts = Counter()
trajectories = []


for episode in range(EPISODES):

    state, _ = env.reset(seed=10000 + episode)

    done = False
    total_reward = 0
    steps = 0
    trajectory = []

    while not done:

        with torch.no_grad():
            state_tensor = torch.tensor(
                state, dtype=torch.float32
            )

            q_values = model(state_tensor)
            action = q_values.argmax().item()

        next_state, reward, terminated, truncated, _ = env.step(action)

        done = terminated or truncated

        trajectory.append({
            "state": state.copy(),
            "action": ACTIONS[action],
            "reward": reward,
            "next_state": next_state.copy()
        })

        action_counts[ACTIONS[action]] += 1

        total_reward += reward
        steps += 1
        state = next_state

    rewards.append(total_reward)
    conversions.append(int(terminated))
    episode_lengths.append(steps)
    trajectories.append(trajectory)


# Evaluation results

print("\n===== DQN EVALUATION =====")

print(f"Episodes: {EPISODES}")
print(f"Average Reward: {np.mean(rewards):.2f}")
print(f"Maximum Reward: {np.max(rewards):.2f}")
print(f"Minimum Reward: {np.min(rewards):.2f}")
print(f"Conversion Rate: {np.mean(conversions):.2%}")
print(f"Average Steps: {np.mean(episode_lengths):.2f}")

print("\n===== ACTION DISTRIBUTION =====")

total_actions = sum(action_counts.values())

for action in ACTIONS:
    count = action_counts[action]
    percentage = count / total_actions * 100

    print(f"{action}: {count} ({percentage:.2f}%)")


# Display a trajectory

print("\n===== EXAMPLE TRAJECTORY =====")

for step, transition in enumerate(trajectories[0], 1):
    print(
        f"Step {step} | "
        f"State: {transition['state'].round(2)} | "
        f"Action: {transition['action']} | "
        f"Reward: {transition['reward']} | "
        f"Next state: {transition['next_state'].round(2)}"
    )


# Action distribution

plt.bar(
    ACTIONS,
    [action_counts[a] for a in ACTIONS]
)

plt.title("DQN - Action Distribution")
plt.xlabel("Action")
plt.ylabel("Frequency")
plt.savefig("experiments/v1/results/action_distribution.png")
plt.show()

env.close()
