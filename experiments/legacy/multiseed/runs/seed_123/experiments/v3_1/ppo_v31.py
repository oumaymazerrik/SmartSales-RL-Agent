import torch
import torch.nn as nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):

    def __init__(self, state_dim=6, action_dim=5):
        super().__init__()

        self.actor = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )

        self.critic = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, state):

        logits = self.actor(state)
        probabilities = torch.softmax(logits, dim=-1)
        value = self.critic(state).squeeze(-1)

        return probabilities, value

    @torch.no_grad()
    def select_action(self, state):

        state = torch.as_tensor(
            state, dtype=torch.float32
        )

        distribution = Categorical(
            logits=self.actor(state)
        )

        action = distribution.sample()
        log_prob = distribution.log_prob(action)
        value = self.critic(state).squeeze(-1)

        return action.item(), log_prob.item(), value.item()

    def evaluate_actions(self, states, actions):

        distribution = Categorical(
            logits=self.actor(states)
        )

        log_probs = distribution.log_prob(actions.long())
        entropy = distribution.entropy()
        values = self.critic(states).squeeze(-1)

        return log_probs, values, entropy

    @torch.no_grad()
    def greedy_action(self, state):

        state = torch.as_tensor(
            state, dtype=torch.float32
        )

        return self.actor(state).argmax(dim=-1).item()
