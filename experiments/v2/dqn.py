import torch
import torch.nn as nn


class DQN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 4)
        )

    def forward(self, state):
        return self.network(state)


if __name__ == "__main__":
    model = DQN()

    state = torch.tensor(
        [0.3, 0.8, 0.9, 0.4],
        dtype=torch.float32
    )

    q_values = model(state)

    print("State:", state)
    print("Q-values:", q_values.detach())
    print("Best action:", torch.argmax(q_values).item())
