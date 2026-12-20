import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F


class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1),
        )

    def forward(self, states):
        return Categorical(logits=self.actor(states)), self.critic(states).squeeze(-1)


def discounted_returns(rewards, gamma):
    returns = np.empty(len(rewards), dtype=np.float32)
    total = 0.0
    for index in reversed(range(len(rewards))):
        total = rewards[index] + gamma * total
        returns[index] = total
    return returns


def generalized_advantages(rewards, values, gamma, gae_lambda):
    advantages = np.empty(len(rewards), dtype=np.float32)
    advantage = 0.0
    next_value = 0.0
    for index in reversed(range(len(rewards))):
        delta = rewards[index] + gamma * next_value - values[index]
        advantage = delta + gamma * gae_lambda * advantage
        advantages[index] = advantage
        next_value = values[index]
    return advantages


def update_policy(model, optimizer, trajectories, algorithm, gamma):
    states, actions, old_log_probs, targets, advantages = [], [], [], [], []
    for steps in trajectories:
        episode_states, episode_actions, rewards, log_probs, values = zip(*steps)
        values = np.asarray(values, dtype=np.float32)
        if algorithm == "ppo":
            episode_advantages = generalized_advantages(rewards, values, gamma, 0.95)
            returns = episode_advantages + values
        else:
            returns = discounted_returns(rewards, gamma)
            episode_advantages = returns - values
        states.extend(episode_states)
        actions.extend(episode_actions)
        old_log_probs.extend(log_probs)
        targets.extend(returns)
        advantages.extend(episode_advantages)

    states = torch.as_tensor(np.asarray(states), dtype=torch.float32)
    actions = torch.as_tensor(actions, dtype=torch.long)
    old_log_probs = torch.as_tensor(old_log_probs, dtype=torch.float32)
    targets = torch.as_tensor(targets, dtype=torch.float32)
    advantages = torch.as_tensor(advantages, dtype=torch.float32)
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

    stats = []
    epochs = 4 if algorithm == "ppo" else 1
    for _ in range(epochs):
        batches = torch.randperm(len(states)).split(64) if algorithm == "ppo" else [torch.arange(len(states))]
        for batch in batches:
            distribution, values = model(states[batch])
            log_probs = distribution.log_prob(actions[batch])
            log_ratio = log_probs - old_log_probs[batch]
            ratio = log_ratio.exp()
            if algorithm == "ppo":
                clipped = ratio.clamp(0.8, 1.2) * advantages[batch]
                actor_loss = -torch.minimum(ratio * advantages[batch], clipped).mean()
            else:
                actor_loss = -(log_probs * advantages[batch]).mean()
            critic_loss = F.mse_loss(values, targets[batch])
            entropy = distribution.entropy().mean()
            loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            stats.append([
                actor_loss.item(), critic_loss.item(), entropy.item(),
                (ratio - 1 - log_ratio).mean().item(),
                ((ratio - 1).abs() > 0.2).float().mean().item(),
            ])
    names = ("actor_loss", "critic_loss", "entropy", "approx_kl", "clip_fraction")
    metrics = dict(zip(names, np.mean(stats, axis=0)))
    if algorithm == "vpg":
        del metrics["approx_kl"], metrics["clip_fraction"]
    return metrics
