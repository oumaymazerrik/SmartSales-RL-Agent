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
        [0.774, 0.439, 0.859, 0.628, 0.019, 1.0],
        dtype=torch.float32
    )

    actions = [
        "Email",
        "Call",
        "Demo",
        "Wait",
        "Disqualify"
    ]

    with torch.no_grad():
        q_values = model(state)

    print("State:", state)

    print("\n===== Q-VALUES =====")

    for action, value in zip(actions, q_values):
        print(f"{action}: {value.item():.4f}")

    best_action = q_values.argmax().item()

    print("\nBest Action:", actions[best_action])
