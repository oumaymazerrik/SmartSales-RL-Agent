
import gymnasium as gym
from gymnasium import spaces
import numpy as np


class SalesEnvV3(gym.Env):

    ACTIONS = {
        0: "Email",
        1: "Call",
        2: "Demo",
        3: "Wait",
        4: "Disqualify"
    }

    def __init__(self):
        super().__init__()

        self.max_steps = 20

        # 5 discrete actions
        self.action_space = spaces.Discrete(5)

        # 6 state variables
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(6,),
            dtype=np.float32
        )

        self.costs = {
            0: 0.2,
            1: 0.5,
            2: 1.5,
            3: 0.3,
            4: 0.0
        }

        self.state = None
        self.steps = 0
        self.done = False

    # ==========================================
    # RESET ENVIRONMENT
    # ==========================================

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        engagement = self.np_random.uniform(0, 1)
        interest = self.np_random.uniform(0, 1)
        budget = self.np_random.uniform(0, 1)
        readiness = self.np_random.uniform(0, 0.9)
        fatigue = self.np_random.uniform(0, 0.2)

        remaining_time = 1.0

        self.steps = 0
        self.done = False

        self.state = np.array(
            [
                engagement,
                interest,
                budget,
                readiness,
                fatigue,
                remaining_time
            ],
            dtype=np.float32
        )

        return self.state.copy(), {}

    # ==========================================
    # TRANSITION PROBABILITIES
    # ==========================================

    def get_probabilities(self, action):

        engagement, interest, budget, readiness, fatigue, _ = self.state

        if action == 0:

            # Email
            p_positive = 0.6 * engagement * (1 - fatigue)

        elif action == 1:

            # Call
            p_positive = 0.5 * interest * (1 - fatigue)

        elif action == 2:

            # Demo
            p_positive = (
                0.4 * interest * budget * (1 - fatigue)
            )

        else:
            raise ValueError("Action has no reaction probabilities")

        p_neutral = 0.30

        p_negative = 1.0 - p_positive - p_neutral

        probabilities = np.array(
            [p_positive, p_neutral, p_negative],
            dtype=np.float64
        )

        probabilities /= probabilities.sum()

        return probabilities

    # ==========================================
    # SAMPLE CUSTOMER REACTION
    # ==========================================

    def sample_reaction(self, action):

        probabilities = self.get_probabilities(action)

        reaction = self.np_random.choice(
            ["positive", "neutral", "negative"],
            p=probabilities
        )

        return reaction

    # ==========================================
    # STEP FUNCTION
    # ==========================================

    def step(self, action):

        if self.done:
            raise RuntimeError("Reset the environment first")

        if not self.action_space.contains(action):
            raise ValueError("Invalid action")

        self.steps += 1

        engagement, interest, budget, readiness, fatigue, _ = (
            self.state.copy()
        )

        reward = -self.costs[action]

        terminated = False
        truncated = False

        reaction = None
        outcome = "ongoing"

        # --------------------------------------
        # ACTION 0: EMAIL
        # --------------------------------------

        if action == 0:

            reaction = self.sample_reaction(action)

            if reaction == "positive":

                if engagement < 1.0:
                    engagement += 0.10
                    reward += 1.0

            elif reaction == "negative":

                engagement -= 0.05
                reward -= 1.0

            fatigue += 0.05

        # --------------------------------------
        # ACTION 1: CALL
        # --------------------------------------

        elif action == 1:

            reaction = self.sample_reaction(action)

            if reaction == "positive":

                if interest < 1.0:
                    interest += 0.15
                    reward += 2.0

            elif reaction == "negative":

                interest -= 0.10
                reward -= 2.0

            fatigue += 0.10

        # --------------------------------------
        # ACTION 2: DEMO
        # --------------------------------------

        elif action == 2:

            reaction = self.sample_reaction(action)

            if reaction == "positive":

                readiness += 0.30
                reward += 5.0

            elif reaction == "negative":

                interest -= 0.10
                reward -= 3.0

            fatigue += 0.15

        # --------------------------------------
        # ACTION 3: WAIT
        # --------------------------------------

        elif action == 3:

            fatigue -= 0.20

        # --------------------------------------
        # ACTION 4: DISQUALIFY
        # --------------------------------------

        elif action == 4:

            terminated = True

            if budget < 0.30:

                reward += 0
                outcome = "qualified_disqualification"

            else:

                reward -= 15
                outcome = "unjustified_disqualification"

        # --------------------------------------
        # CLIP STATE VALUES
        # --------------------------------------

        engagement = np.clip(engagement, 0, 1)
        interest = np.clip(interest, 0, 1)
        budget = np.clip(budget, 0, 1)
        readiness = np.clip(readiness, 0, 1)
        fatigue = np.clip(fatigue, 0, 1)

        # --------------------------------------
        # CONVERSION
        # --------------------------------------

        if not terminated:

            if (
                action == 2
                and reaction == "positive"
                and readiness >= 0.95
            ):

                reward += 50
                terminated = True
                outcome = "conversion"

        # --------------------------------------
        # CHURN
        # --------------------------------------

        if not terminated:

            if reaction == "negative" and fatigue >= 0.8:

                p_churn = 0.5 * fatigue

                if self.np_random.random() < p_churn:

                    reward -= 25
                    terminated = True
                    outcome = "churn"

        # --------------------------------------
        # TIMEOUT
        # --------------------------------------

        if not terminated and self.steps >= self.max_steps:

            reward -= 10
            terminated = True
            outcome = "timeout"

        remaining_time = max(
            0.0,
            (self.max_steps - self.steps) / self.max_steps
        )

        # --------------------------------------
        # NEXT STATE
        # --------------------------------------

        self.state = np.array(
            [
                engagement,
                interest,
                budget,
                readiness,
                fatigue,
                remaining_time
            ],
            dtype=np.float32
        )

        self.done = terminated or truncated

        info = {
            "action": self.ACTIONS[action],
            "reaction": reaction,
            "outcome": outcome,
            "step": self.steps,
            "conversion": outcome == "conversion",
            "churn": outcome == "churn"
        }

        return (
            self.state.copy(),
            float(reward),
            terminated,
            truncated,
            info
        )


# ==========================================
# TEST ENVIRONMENT
# ==========================================

if __name__ == "__main__":

    from gymnasium.utils.env_checker import check_env

    env = SalesEnvV3()

    check_env(env)

    print("Environment V3 validated!")

    state, _ = env.reset(seed=42)

    print("\nInitial state:", state.round(3))

    total_reward = 0
    done = False

    env.action_space.seed(42)

    while not done:

        action = env.action_space.sample()

        next_state, reward, terminated, truncated, info = (
            env.step(action)
        )

        done = terminated or truncated

        total_reward += reward

        print(
            f"\nStep: {info['step']}"
            f"\nAction: {info['action']}"
            f"\nReaction: {info['reaction']}"
            f"\nReward: {reward:.2f}"
            f"\nNext state: {next_state.round(3)}"
            f"\nOutcome: {info['outcome']}"
        )

    print("\n========================")
    print(f"Total Reward: {total_reward:.2f}")
    print(f"Final Outcome: {info['outcome']}")
    print("========================")

    env.close()

