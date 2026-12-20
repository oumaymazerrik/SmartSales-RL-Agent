"""Experimental SmartSales environment v3.2.

Keep experiments/v3_1/sales_env_v31.py unchanged.
All coefficients below are *design hypotheses*, not calibrated CRM facts.
This module does not modify any deployed PPO checkpoint.
"""
from __future__ import annotations

import gymnasium as gym
from gymnasium import spaces
import numpy as np


class SalesEnvV32(gym.Env):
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
        self.costs = {0: 0.35, 1: 0.75, 2: 2.0, 3: 0.4, 4: 0.0}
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
        """[positive, neutral, negative] for commercial contact actions."""
        if action not in (0, 1, 2):
            raise ValueError("Reaction probabilities only exist for Email, Call and Demo")
        e, i, b, r, f, _ = map(float, self.state)
        fatigue_multiplier = 1.0 - 0.65 * f
        if action == 0:  # Email useful early in a relationship.
            p_positive = (0.23 + 0.35 * e + 0.18 * i) * fatigue_multiplier
        elif action == 1:  # Call builds interest and readiness.
            p_positive = (0.16 + 0.18 * e + 0.38 * i + 0.12 * r) * fatigue_multiplier
        else:  # A successful demo requires actual qualification.
            qualification = 0.20 * e + 0.35 * i + 0.20 * b + 0.25 * r
            # Low interest/readiness explicitly dampens early demos.
            preparation_gate = 0.15 + 0.85 * min(i, r)
            p_positive = (0.08 + 0.82 * qualification) * preparation_gate * fatigue_multiplier
        p_positive = float(np.clip(p_positive, 0.0, 1.0))
        p_negative = (1.0 - p_positive) * (0.20 + 0.50 * f)
        probs = np.array([p_positive, 1.0 - p_positive - p_negative, p_negative], dtype=np.float64)
        probs = np.clip(probs, 0.0, 1.0)
        return probs / probs.sum()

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

        if action == 0:  # EMAIL: develops engagement, with small interest lift.
            if reaction == "positive":
                de = min(0.14, 1.0 - e)
                di = min(0.06, 1.0 - i)
                e += de
                i += di
                reward += 1.8 * de / 0.14 + 0.7 * di / 0.06
            elif reaction == "negative":
                e -= 0.06
                i -= 0.02
                reward -= 1.0
            f += 0.04

        elif action == 1:  # CALL: improves interest and readiness.
            if reaction == "positive":
                di = min(0.17, 1.0 - i)
                dr = min(0.12, 1.0 - r)
                i += di
                r += dr
                reward += 2.0 * di / 0.17 + 2.5 * dr / 0.12
            elif reaction == "negative":
                i -= 0.10
                r -= 0.04
                reward -= 2.0
            f += 0.10

        elif action == 2:  # DEMO: stronger when prospect is prepared.
            if reaction == "positive":
                dr = min(0.26, 1.0 - r)
                di = min(0.05, 1.0 - i)
                r += dr
                i += di
                reward += 3.0 * dr / 0.26 + 0.5 * di / 0.05
            elif reaction == "negative":
                i -= 0.08
                r -= 0.05
                reward -= 3.0
            f += 0.16

        elif action == 3:  # WAIT: reduces fatigue but consumes a time step.
            reward = -0.3 if f >= 0.25 else -1.0
            f -= 0.20

        elif action == 4:
            terminated = True
            if b < 0.30:
                reward, outcome = 0.0, "qualified_disqualification"
            else:
                reward, outcome = -25.0, "unjustified_disqualification"

        e, i, b, r, f = [float(np.clip(v, 0.0, 1.0)) for v in (e, i, b, r, f)]

        # Conversion isn't restricted to Demo: a successful qualifying call
        # can close a ready prospect. Email itself is not counted as conversion.
        if (
            not terminated and reaction == "positive" and action in (1, 2)
            and r >= 0.95 and b >= 0.30 and i >= 0.55
        ):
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
    check_env(SalesEnvV32(), skip_render_check=True)
    env = SalesEnvV32()
    state, _ = env.reset(seed=42)
    print("SalesEnvV32 Gymnasium check: PASS")
    print("Initial state:", state.round(3))
    for a in (0, 1, 2):
        print(env.ACTIONS[a], env.get_probabilities(a).round(3))
