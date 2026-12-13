
import gymnasium as gym
from gymnasium import spaces
import numpy as np


class SalesEnvV31(gym.Env):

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

        self.action_space = spaces.Discrete(5)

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
    # NEW TRANSITION PROBABILITIES
    # ==========================================

    def get_probabilities(self, action):

        E, I, B, R, F, T = map(float, self.state)

        fatigue_factor = 1.0 - 0.5 * F

        # EMAIL
        if action == 0:

            p_positive = (
                0.2 + 0.6 * E
            ) * fatigue_factor

        # CALL
        elif action == 1:

            p_positive = (
                0.15
                + 0.3 * E
                + 0.4 * I
            ) * fatigue_factor

        # DEMO
        elif action == 2:

            p_positive = (
                0.1
                + 0.2 * E
                + 0.3 * I
                + 0.2 * B
                + 0.2 * R
            ) * fatigue_factor

        else:

            raise ValueError(
                "Action has no reaction probabilities"
            )

        p_positive = np.clip(
            p_positive, 0.0, 1.0
        )

        # Negative reaction depends on fatigue
        p_negative = (
            (1.0 - p_positive)
            * (0.2 + 0.5 * F)
        )

        # Remaining probability is neutral
        p_neutral = (
            1.0 - p_positive - p_negative
        )

        probabilities = np.array(
            [
                p_positive,
                p_neutral,
                p_negative
            ],
            dtype=np.float64
        )

        probabilities = np.clip(
            probabilities, 0.0, 1.0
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

        return str(reaction)

    # ==========================================
    # STEP FUNCTION
    # ==========================================

    def step(self, action):

        if self.state is None or self.done:

            raise RuntimeError(
                "Reset the environment first"
            )

        if not self.action_space.contains(action):

            raise ValueError("Invalid action")

        action = int(action)

        self.steps += 1

        engagement, interest, budget, readiness, fatigue, _ = (
            map(float, self.state)
        )

        reward = -self.costs[action]

        terminated = False
        truncated = False

        reaction = None
        probabilities = None
        outcome = "ongoing"

        # ======================================
        # ACTION 0: EMAIL
        # ======================================

        if action == 0:

            probabilities = self.get_probabilities(action)
            reaction = self.sample_reaction(action)

            if reaction == "positive":

                improvement = min(
                    0.10,
                    1.0 - engagement
                )

                engagement += improvement

                # Reward proportional to real progress
                reward += 1.0 * improvement / 0.10

            elif reaction == "negative":

                engagement -= 0.05
                reward -= 1.0

            fatigue += 0.05

        # ======================================
        # ACTION 1: CALL
        # ======================================

        elif action == 1:

            probabilities = self.get_probabilities(action)
            reaction = self.sample_reaction(action)

            if reaction == "positive":

                improvement = min(
                    0.15,
                    1.0 - interest
                )

                interest += improvement

                reward += 2.0 * improvement / 0.15

            elif reaction == "negative":

                interest -= 0.10
                reward -= 2.0

            fatigue += 0.10

        # ======================================
        # ACTION 2: DEMO
        # ======================================

        elif action == 2:

            probabilities = self.get_probabilities(action)
            reaction = self.sample_reaction(action)

            if reaction == "positive":

                improvement = min(
                    0.30,
                    1.0 - readiness
                )

                readiness += improvement

                reward += 5.0 * improvement / 0.30

            elif reaction == "negative":

                interest -= 0.10
                reward -= 3.0

            fatigue += 0.15

        # ======================================
        # ACTION 3: WAIT
        # ======================================

        elif action == 3:

            # Useful waiting
            if fatigue >= 0.10:

                reward = -0.3

            # Unnecessary waiting
            else:

                reward = -1.0

            fatigue -= 0.20

        # ======================================
        # ACTION 4: DISQUALIFY
        # ======================================

        elif action == 4:

            terminated = True

            if budget < 0.30:

                reward = 0.0

                outcome = (
                    "qualified_disqualification"
                )

            else:

                reward = -25.0

                outcome = (
                    "unjustified_disqualification"
                )

        # ======================================
        # CLIP STATE VARIABLES
        # ======================================

        engagement = float(
            np.clip(engagement, 0, 1)
        )

        interest = float(
            np.clip(interest, 0, 1)
        )

        budget = float(
            np.clip(budget, 0, 1)
        )

        readiness = float(
            np.clip(readiness, 0, 1)
        )

        fatigue = float(
            np.clip(fatigue, 0, 1)
        )

        # ======================================
        # CONVERSION
        # ======================================

        if not terminated:

            if (
                action == 2
                and reaction == "positive"
                and readiness >= 0.95
                and budget >= 0.30
            ):

                reward += 50.0

                terminated = True

                outcome = "conversion"

        # ======================================
        # CHURN
        # ======================================

        if not terminated:

            if (
                reaction == "negative"
                and fatigue >= 0.8
            ):

                p_churn = 0.5 * fatigue

                if self.np_random.random() < p_churn:

                    reward -= 25.0

                    terminated = True

                    outcome = "churn"

        # ======================================
        # TIMEOUT
        # ======================================

        if (
            not terminated
            and self.steps >= self.max_steps
        ):

            reward -= 20.0

            terminated = True

            outcome = "timeout"

        # ======================================
        # REMAINING TIME
        # ======================================

        remaining_time = max(
            0.0,
            (self.max_steps - self.steps)
            / self.max_steps
        )

        # ======================================
        # NEXT STATE
        # ======================================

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

            "churn": outcome == "churn",

            "probabilities": (
                probabilities.tolist()
                if probabilities is not None
                else None
            )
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

    env = SalesEnvV31()

    check_env(
        env,
        skip_render_check=True
    )

    print("Environment V3.1 validated!")

    state, _ = env.reset(seed=42)

    print("\nInitial state:", state.round(3))

    # Display initial reaction probabilities

    print("\n===== INITIAL PROBABILITIES =====")

    for action in [0, 1, 2]:

        p = env.get_probabilities(action)

        print(
            f"{env.ACTIONS[action]} | "
            f"Positive: {p[0]:.2%} | "
            f"Neutral: {p[1]:.2%} | "
            f"Negative: {p[2]:.2%}"
        )

    # Generate a random trajectory

    total_reward = 0.0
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

        if info["probabilities"] is not None:

            p = info["probabilities"]

            print(
                f"Probabilities: "
                f"Positive={p[0]:.2%}, "
                f"Neutral={p[1]:.2%}, "
                f"Negative={p[2]:.2%}"
            )

    print("\n========================")
    print(f"Total Reward: {total_reward:.2f}")
    print(f"Final Outcome: {info['outcome']}")
    print("========================")

    env.close()
