import torch
import torch.nn as nn


class DQN(nn.Module):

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
        return self.network(state)


if __name__ == "__main__":

    model = DQN()

    state = torch.tensor(
        [0.7, 0.8, 0.9, 0.6, 0.1, 1.0],
        dtype=torch.float32
    )

    with torch.no_grad():
        q_values = model(state)

    print("State:", state)
    print("Q-values:", q_values)
    print("Best action:", q_values.argmax().item())
