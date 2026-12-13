import gymnasium as gym
from gymnasium import spaces
import numpy as np


class SalesEnv(gym.Env):

    def __init__(self):
        super().__init__()

        # Actions : Email, Call, Demo, Wait
        self.action_space = spaces.Discrete(4)

        # Ã‰tat du prospect
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(4,), dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.state = self.np_random.random(4).astype(np.float32)
        self.steps = 0

        return self.state.copy(), {}

    def step(self, action):

        self.steps += 1
        engagement, interest, budget, readiness = self.state

        if action == 0:  # Email
            engagement += 0.1
            reward = 0.5

        elif action == 1:  # Call
            interest += 0.15
            reward = 1.0

        elif action == 2:  # Demo
            if interest > 0.6 and budget > 0.5:
                readiness += 0.3
                reward = 5.0
            else:
                reward = -2.0

        else:  # Wait
            engagement -= 0.05
            reward = -0.1

        self.state = np.clip(
            [engagement, interest, budget, readiness],
            0, 1
        ).astype(np.float32)

        terminated = self.state[3] >= 0.95
        truncated = self.steps >= 20

        if terminated:
            reward += 10

        return self.state.copy(), reward, terminated, truncated, {}


if __name__ == "__main__":
    env = SalesEnv()
    state, _ = env.reset()

    print("Initial state:", state)

    action = env.action_space.sample()
    print("Action:", action)
    print("Result:", env.step(action))
