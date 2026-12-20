"""Experimental SmartSales environment v3.3.

Keep experiments/v3_1/sales_env_v31.py unchanged.
All coefficients below are *design hypotheses*, not calibrated CRM facts.
This module does not modify any deployed PPO checkpoint.
"""
from __future__ import annotations

import gymnasium as gym
from gymnasium import spaces
import numpy as np


class SalesEnvV33(gym.Env):
    metadata = {"render_modes": []}
    ACTIONS = {0: "Email", 1: "Call", 2: "Demo", 3: "Wait", 4: "Disqualify"}

    def __init__(self, max_steps: int = 20):
        super().__init__()
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        self.max_steps = max_steps
        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.Box(0.0, 1.0, (6,), dtype=np.float32)
        # More realistic relative costs are hypotheses to validate in ablations.
        self.costs = {0: 0.30, 1: 0.85, 2: 1.60, 3: 0.30, 4: 0.0}
        self.state = None
        self.steps = 0
        self.done = False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # Keep v3.1 initial ranges for a controlled comparison.
        self.state = np.array([
            self.np_random.uniform(0, 1),    # engagement
            self.np_random.uniform(0, 1),    # interest
            self.np_random.uniform(0, 1),    # budget
            self.np_random.uniform(0, 0.9),  # readiness
            self.np_random.uniform(0, 0.2),  # fatigue
            1.0,                             # remaining steps fraction
        ], dtype=np.float32)
        self.steps = 0
        self.done = False
        return self.state.copy(), {}

    def get_probabilities(self, action: int) -> np.ndarray:
        """Reaction model: pressure is an observable function of fatigue (Markov)."""
        if action not in (0, 1, 2):
            raise ValueError("Reaction probabilities exist only for contact actions")
        e, i, b, r, f, _ = map(float, self.state)
        if action == 0:
            # Early, low-pressure relationship building.
            p_positive = (0.28 + 0.30 * e + 0.20 * i) * (1.0 - 0.45 * f)
        elif action == 1:
            # Calls become less welcome at high fatigue.
            p_positive = (0.14 + 0.22 * e + 0.34 * i + 0.10 * r) * (1.0 - 0.90 * f)
        else:
            # Demos require sufficient interest and readiness.
            qualification = 0.15 * e + 0.38 * i + 0.20 * b + 0.27 * r
            preparation = 0.10 + 0.90 * min(i, r)
            p_positive = (0.06 + 0.90 * qualification) * preparation * (1.0 - 0.65 * f)
        p_positive = float(np.clip(p_positive, 0, 1))
        # Higher fatigue increases the chance of a negative response.
        p_negative = (1.0 - p_positive) * (0.18 + 0.62 * f)
        probabilities = np.array(
            [p_positive, 1.0 - p_positive - p_negative, p_negative],
            dtype=np.float64,
        )
        probabilities = np.clip(probabilities, 0.0, 1.0)
        return probabilities / probabilities.sum()

    def sample_reaction(self, action: int) -> str:
        return str(self.np_random.choice(
            ["positive", "neutral", "negative"], p=self.get_probabilities(action)
        ))

    def step(self, action):
        if self.state is None or self.done:
            raise RuntimeError("Call reset() before step() or after a terminal step")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        action = int(action)
        self.steps += 1
        e, i, b, r, f, _ = map(float, self.state)
        reward = -self.costs[action]
        terminated, truncated = False, False
        reaction, outcome = None, "ongoing"
        probabilities = None

        if action in (0, 1, 2):
            probabilities = self.get_probabilities(action)
            reaction = self.sample_reaction(action)

        fatigue_before = f

        if action == 0:  # Email: low pressure, builds engagement.
            if reaction == "positive":
                de = min(0.14, 1.0 - e)
                di = min(0.06, 1.0 - i)
                e += de
                i += di
                reward += 1.6 * de / 0.14 + 0.8 * di / 0.06
            elif reaction == "negative":
                e -= 0.05
                i -= 0.02
                reward -= 1.0
            f += 0.035

        elif action == 1:  # Call: useful for qualification but repeated calls are costly.
            if reaction == "positive":
                di = min(0.13, 1.0 - i)
                dr = min(0.07, 1.0 - r)
                i += di
                r += dr
                reward += 1.25 * di / 0.13 + 1.05 * dr / 0.07
            elif reaction == "negative":
                i -= 0.09
                r -= 0.04
                reward -= 2.0
            f += 0.12
            # Increasing contact pressure without a hidden history counter.
            reward -= 3.0 * fatigue_before

        elif action == 2:  # Demo: high-value but only when qualified.
            if reaction == "positive":
                dr = min(0.28, 1.0 - r)
                di = min(0.04, 1.0 - i)
                r += dr
                i += di
                reward += 2.4 * dr / 0.28 + 0.5 * di / 0.04
            elif reaction == "negative":
                i -= 0.08
                r -= 0.05
                reward -= 3.0
            f += 0.15
            reward -= 1.5 * fatigue_before

        elif action == 3:  # Wait: fatigue recovery at a time cost.
            reward = -0.25 if f >= 0.20 else -0.90
            f -= 0.22

        elif action == 4:
            terminated = True
            if b < 0.30:
                reward, outcome = 0.0, "qualified_disqualification"
            else:
                reward, outcome = -25.0, "unjustified_disqualification"

        e, i, b, r, f = [float(np.clip(v, 0.0, 1.0)) for v in (e, i, b, r, f)]

        # A Call can close only an already mature, low-fatigue lead.
        # A Demo can progress readiness and then convert.
        if not terminated and reaction == "positive" and b >= 0.30:
            call_conversion = (
                action == 1 and e >= 0.55 and i >= 0.82
                and r >= 0.95 and fatigue_before <= 0.40
            )
            demo_conversion = (
                action == 2 and i >= 0.65
                and r >= 0.95 and fatigue_before <= 0.65
            )
            if call_conversion or demo_conversion:
                reward += 40.0
                terminated, outcome = True, "conversion"

        if not terminated and reaction == "negative" and f >= 0.80:
            if self.np_random.random() < 0.5 * f:
                reward -= 25.0
                terminated, outcome = True, "churn"

        if not terminated and self.steps >= self.max_steps:
            reward -= 20.0
            terminated, outcome = True, "timeout"

        remaining_time = max(0.0, (self.max_steps - self.steps) / self.max_steps)
        self.state = np.array([e, i, b, r, f, remaining_time], dtype=np.float32)
        self.done = terminated or truncated
        info = {
            "action": self.ACTIONS[action], "reaction": reaction,
            "outcome": outcome, "step": self.steps,
            "conversion": outcome == "conversion", "churn": outcome == "churn",
            "probabilities": probabilities.tolist() if probabilities is not None else None,
        }
        return self.state.copy(), float(reward), terminated, truncated, info


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env
    check_env(SalesEnvV33(), skip_render_check=True)
    env = SalesEnvV33()
    state, _ = env.reset(seed=42)
    print("SalesEnvV33 Gymnasium check: PASS")
    print("Initial state:", state.round(3))
    for a in (0, 1, 2):
        print(env.ACTIONS[a], env.get_probabilities(a).round(3))
