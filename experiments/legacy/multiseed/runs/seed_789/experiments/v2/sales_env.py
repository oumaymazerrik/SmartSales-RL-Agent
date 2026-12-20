import gymnasium as gym
from gymnasium import spaces
import numpy as np


class SalesEnv(gym.Env):

    def __init__(self):
        super().__init__()

        self.action_space = spaces.Discrete(4)

        self.observation_space = spaces.Box(
            low=0,
            high=1,
            shape=(4,),
            dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.state = self.np_random.random(4).astype(np.float32)

        # Aucun prospect dÃ©jÃ  converti au dÃ©part
        self.state[3] = min(self.state[3], 0.90)

        self.steps = 0

        return self.state.copy(), {}

    def step(self, action):

        self.steps += 1

        engagement, interest, budget, readiness = self.state

        # EMAIL
        if action == 0:

            if engagement < 1.0:
                engagement += 0.10
                reward = 0.5
            else:
                reward = -0.5

        # CALL
        elif action == 1:

            if interest < 1.0:
                interest += 0.15
                reward = 1.0
            else:
                reward = -1.0

        # DEMO
        elif action == 2:

            if interest > 0.6 and budget > 0.5:
                readiness += 0.30
                reward = 5.0
            else:
                reward = -2.0

        # WAIT
        else:

            engagement -= 0.05
            reward = -0.1

        self.state = np.clip(
            [engagement, interest, budget, readiness],
            0, 1
        ).astype(np.float32)

        terminated = bool(self.state[3] >= 0.95)

        truncated = bool(
            self.steps >= 20 and not terminated
        )

        if terminated:
            reward += 30

        elif truncated:
            reward -= 5

        return (
            self.state.copy(),
            reward,
            terminated,
            truncated,
            {}
        )


if __name__ == "__main__":

    env = SalesEnv()

    state, _ = env.reset()

    print("Initial state:", state)

    action = env.action_space.sample()

    print("Action:", action)
    print("Result:", env.step(action))
