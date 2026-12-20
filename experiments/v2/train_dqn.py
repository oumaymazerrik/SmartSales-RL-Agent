import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from experiments.v2.sales_env import SalesEnv
from experiments.v2.dqn import DQN
from experiments.common.replay_buffer import ReplayBuffer


# Hyperparameters
EPISODES = 2000
GAMMA = 0.99
LR = 0.001
BATCH_SIZE = 64
EPSILON = 1.0
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.995
TARGET_UPDATE = 10


# Initialization
env = SalesEnv()

policy_net = DQN()
target_net = DQN()

target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = optim.Adam(policy_net.parameters(), lr=LR)
criterion = nn.SmoothL1Loss()

memory = ReplayBuffer(10000)

rewards_history = []
loss_history = []
conversions = []


# Action selection
def select_action(state, epsilon):

    if random.random() < epsilon:
        return env.action_space.sample()

    with torch.no_grad():
        state = torch.tensor(state, dtype=torch.float32)
        return policy_net(state).argmax().item()


# Model optimization
def optimize_model():

    if len(memory) < BATCH_SIZE:
        return

    batch = memory.sample(BATCH_SIZE)

    states, actions, rewards, next_states, dones = zip(*batch)

    states = torch.tensor(
        np.array(states), dtype=torch.float32
    )

    actions = torch.tensor(
        actions, dtype=torch.long
    ).unsqueeze(1)

    rewards = torch.tensor(
        rewards, dtype=torch.float32
    )

    next_states = torch.tensor(
        np.array(next_states), dtype=torch.float32
    )

    dones = torch.tensor(
        dones, dtype=torch.float32
    )

    # Current Q-values
    q_values = policy_net(states).gather(
        1, actions
    ).squeeze(1)

    # Bellman target
    with torch.no_grad():
        next_q = target_net(next_states).max(1).values

        targets = rewards + GAMMA * next_q * (1 - dones)

    # Loss
    loss = criterion(q_values, targets)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    loss_history.append(loss.item())


# Training loop
for episode in range(EPISODES):

    state, _ = env.reset()

    done = False
    total_reward = 0

    while not done:

        action = select_action(state, EPSILON)

        next_state, reward, terminated, truncated, _ = env.step(action)

        done = terminated or truncated

        memory.push(
            state,
            action,
            reward,
            next_state,
            terminated
        )

        optimize_model()

        state = next_state
        total_reward += reward

    rewards_history.append(total_reward)
    conversions.append(int(terminated))

    EPSILON = max(
        EPSILON_MIN,
        EPSILON * EPSILON_DECAY
    )

    if (episode + 1) % TARGET_UPDATE == 0:
        target_net.load_state_dict(
            policy_net.state_dict()
        )

    if (episode + 1) % 100 == 0:

        print(
            f"Episode {episode + 1}/{EPISODES} | "
            f"Avg Reward: {np.mean(rewards_history[-100:]):.2f} | "
            f"Conversion: {np.mean(conversions[-100:]):.2%} | "
            f"Epsilon: {EPSILON:.3f}"
        )


# Save model
torch.save(policy_net.state_dict(), "experiments/v2/results/dqn_model.pth")

print("Training completed!")
print("Model saved!")


# Visualization
plt.plot(rewards_history, alpha=0.4, label="Reward")

moving_average = np.convolve(
    rewards_history,
    np.ones(100) / 100,
    mode="valid"
)

plt.plot(
    range(99, EPISODES),
    moving_average,
    label="Moving Average (100)"
)

plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("DQN Training - SmartSales")
plt.legend()
plt.savefig("experiments/v2/results/training_rewards.png")
plt.show()

env.close()

