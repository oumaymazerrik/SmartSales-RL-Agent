import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from experiments.common.replay_buffer import ReplayBuffer
from experiments.v3_1.dqn_v31 import DQN
from experiments.v3_1.policy_gradient import ActorCritic, update_policy
from experiments.v3_1.sales_env_v31 import SalesEnvV31


RESULTS = Path(__file__).resolve().parent / "results"
GAMMA = 0.99


def train_ddqn(env, episodes, seed):
    dimensions = (env.observation_space.shape[0], env.action_space.n)
    online, target = DQN(*dimensions), DQN(*dimensions)
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.Adam(online.parameters(), lr=0.001)
    replay = ReplayBuffer(50_000)
    history = []

    for episode in range(episodes):
        state, _ = env.reset(seed=seed if episode == 0 else None)
        epsilon = max(0.01, 0.9995 ** episode)
        done = False
        total_reward = 0.0
        losses = []
        while not done:
            with torch.no_grad():
                action = (
                    env.action_space.sample() if random.random() < epsilon
                    else online(torch.as_tensor(state)).argmax().item()
                )
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            replay.push(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            if len(replay) < 64:
                continue
            states, actions, rewards, next_states, ends = zip(*replay.sample(64))
            states = torch.as_tensor(np.asarray(states))
            next_states = torch.as_tensor(np.asarray(next_states))
            actions = torch.as_tensor(actions)
            rewards = torch.as_tensor(rewards, dtype=torch.float32)
            ends = torch.as_tensor(ends, dtype=torch.bool)
            prediction = online(states).gather(1, actions[:, None]).squeeze(1)
            with torch.no_grad():
                best_actions = online(next_states).argmax(dim=1, keepdim=True)
                future = target(next_states).gather(1, best_actions).squeeze(1)
                expected = rewards + GAMMA * future.masked_fill(ends, 0.0)
            loss = F.smooth_l1_loss(prediction, expected)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(online.parameters(), 10.0)
            optimizer.step()
            losses.append(loss.item())
        if (episode + 1) % 10 == 0:
            target.load_state_dict(online.state_dict())
        history.append({
            "episode": episode + 1, "total_reward": total_reward, "steps": info["step"],
            "outcome": info["outcome"], "epsilon": epsilon,
            "loss": np.mean(losses) if losses else None,
        })
    return online, history, []


def train_policy(env, algorithm, episodes, seed):
    model = ActorCritic(env.observation_space.shape[0], env.action_space.n)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0003)
    trajectories, history, updates = [], [], []
    transitions = 0
    for episode in range(episodes):
        state, _ = env.reset(seed=seed if episode == 0 else None)
        steps = []
        done = False
        while not done:
            with torch.no_grad():
                distribution, value = model(torch.as_tensor(state))
                action = distribution.sample()
                log_prob = distribution.log_prob(action).item()
            next_state, reward, terminated, truncated, info = env.step(action.item())
            steps.append((state, action.item(), reward, log_prob, value.item()))
            state = next_state
            done = terminated or truncated
        trajectories.append(steps)
        transitions += len(steps)
        history.append({
            "episode": episode + 1, "total_reward": sum(step[2] for step in steps),
            "steps": len(steps), "outcome": info["outcome"],
        })
        ready = transitions >= 2048 if algorithm == "ppo" else len(trajectories) >= 32
        if ready or episode + 1 == episodes:
            metrics = update_policy(model, optimizer, trajectories, algorithm, GAMMA)
            updates.append({
                "update": len(updates) + 1, "episode": episode + 1,
                "transitions": transitions, **metrics,
            })
            trajectories.clear()
            transitions = 0
    return model, history, updates


def main():
    parser = argparse.ArgumentParser(description="Train DDQN, VPG or PPO on SalesEnv V3.1.")
    parser.add_argument("algorithm", choices=("ddqn", "vpg", "ppo"))
    parser.add_argument("--episodes", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error("episodes must be positive and seed must be nonnegative")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    env = SalesEnvV31()
    env.action_space.seed(args.seed)
    try:
        if args.algorithm == "ddqn":
            model, history, updates = train_ddqn(env, args.episodes, args.seed)
        else:
            model, history, updates = train_policy(env, args.algorithm, args.episodes, args.seed)
    finally:
        env.close()
    output = args.output_dir / args.algorithm / "training"
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(output / "training_history.csv", index=False)
    if updates:
        pd.DataFrame(updates).to_csv(output / "updates.csv", index=False)
    torch.save(model.state_dict(), output / f"{args.algorithm}_v31_model.pth")
    print(f"{args.algorithm.upper()}: {len(history)} episodes across {sum(row['steps'] for row in history)} transitions")
    print(f"Average reward: {np.mean([row['total_reward'] for row in history]):.4f}")
    print(f"Conversion rate: {np.mean([row['outcome'] == 'conversion' for row in history]):.2%}")
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
