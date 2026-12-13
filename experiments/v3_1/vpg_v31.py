import torch
import torch.nn as nn
from torch.distributions import Categorical


class PolicyNetwork(nn.Module):

    def __init__(self, state_dim=6, action_dim=5):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )

    def forward(self, state):
        return torch.softmax(self.network(state), dim=-1)

    def select_action(self, state):
        state = torch.as_tensor(state, dtype=torch.float32)
        probabilities = self.forward(state)
        distribution = Categorical(probs=probabilities)
        action = distribution.sample()

        return action.item(), distribution.log_prob(action)

    @torch.no_grad()
    def greedy_action(self, state):
        state = torch.as_tensor(state, dtype=torch.float32)
        return self.forward(state).argmax(dim=-1).item()
