
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from pathlib import Path
from collections import Counter

from experiments.v3.sales_env_v3 import SalesEnvV3
from experiments.v3.dqn_v3 import DQN


# ==========================================
# CONFIGURATION
# ==========================================

EPISODES = 1000
SEED = 10000

RESULTS_DIR = Path(__file__).resolve().parent / "results"
EVAL_DIR = RESULTS_DIR / "evaluation"

EVAL_DIR.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(1)

ACTIONS = [
    "Email",
    "Call",
    "Demo",
    "Wait",
    "Disqualify"
]

OUTCOMES = [
    "conversion",
    "churn",
    "timeout",
    "qualified_disqualification",
    "unjustified_disqualification"
]


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

model = DQN(
    state_dim=6,
    action_dim=5
)

model.load_state_dict(
    torch.load(
        RESULTS_DIR / "dqn_v3_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

print("DQN V3 model loaded successfully!")


# ==========================================
# ACTION SELECTION
# ==========================================

def select_action(state, agent, rng):

    if agent == "Random":
        return int(rng.integers(0, 5))

    with torch.no_grad():

        state_tensor = torch.tensor(
            state,
            dtype=torch.float32
        )

        q_values = model(state_tensor)

        return q_values.argmax().item()


# ==========================================
# EVALUATION FUNCTION
# ==========================================

def evaluate(agent):

    env = SalesEnvV3()

    rng = np.random.default_rng(SEED)

    episode_logs = []
    trajectory_logs = []

    action_counts = Counter()
    outcome_counts = Counter()

    print(f"\nEvaluating {agent} Agent...")

    for episode in range(EPISODES):

        state, _ = env.reset(
            seed=SEED + episode
        )

        done = False
        total_reward = 0.0
        steps = 0

        initial_state = state.copy()

        while not done:

            action = select_action(
                state,
                agent,
                rng
            )

            next_state, reward, terminated, truncated, info = (
                env.step(action)
            )

            done = terminated or truncated

            steps += 1
            total_reward += reward

            action_counts[info["action"]] += 1

            # Save complete transition

            trajectory_logs.append({

                "agent": agent,
                "episode": episode + 1,
                "step": steps,

                "engagement": float(state[0]),
                "interest": float(state[1]),
                "budget": float(state[2]),
                "readiness": float(state[3]),
                "fatigue": float(state[4]),
                "remaining_time": float(state[5]),

                "action": info["action"],
                "reaction": info["reaction"],
                "reward": reward,

                "next_engagement": float(next_state[0]),
                "next_interest": float(next_state[1]),
                "next_budget": float(next_state[2]),
                "next_readiness": float(next_state[3]),
                "next_fatigue": float(next_state[4]),
                "next_remaining_time": float(next_state[5]),

                "outcome": info["outcome"]

            })

            state = next_state

        # End of episode

        outcome = info["outcome"]

        outcome_counts[outcome] += 1

        episode_logs.append({

            "agent": agent,
            "episode": episode + 1,
            "total_reward": total_reward,
            "steps": steps,
            "conversion": int(info["conversion"]),
            "churn": int(info["churn"]),
            "outcome": outcome,

            "initial_engagement": float(initial_state[0]),
            "initial_interest": float(initial_state[1]),
            "initial_budget": float(initial_state[2]),
            "initial_readiness": float(initial_state[3]),
            "initial_fatigue": float(initial_state[4])

        })

    env.close()

    episodes_df = pd.DataFrame(episode_logs)
    trajectories_df = pd.DataFrame(trajectory_logs)

    # Save results

    episodes_df.to_csv(
        EVAL_DIR / f"{agent.lower()}_episodes.csv",
        index=False
    )

    trajectories_df.to_csv(
        EVAL_DIR / f"{agent.lower()}_trajectories.csv",
        index=False
    )

    # Calculate metrics

    metrics = {

        "Agent": agent,

        "Episodes": EPISODES,

        "Average Reward": episodes_df["total_reward"].mean(),

        "Reward Std": episodes_df["total_reward"].std(),

        "Maximum Reward": episodes_df["total_reward"].max(),

        "Minimum Reward": episodes_df["total_reward"].min(),

        "Conversion Rate": (
            outcome_counts["conversion"] / EPISODES * 100
        ),

        "Churn Rate": (
            outcome_counts["churn"] / EPISODES * 100
        ),

        "Timeout Rate": (
            outcome_counts["timeout"] / EPISODES * 100
        ),

        "Qualified Disqualification": (
            outcome_counts["qualified_disqualification"]
            / EPISODES * 100
        ),

        "Unjustified Disqualification": (
            outcome_counts["unjustified_disqualification"]
            / EPISODES * 100
        ),

        "Average Steps": episodes_df["steps"].mean()

    }

    # Print results

    print(f"\n===== {agent.upper()} EVALUATION =====")

    for key, value in metrics.items():

        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.2f}")
        else:
            print(f"{key}: {value}")

    print("\n===== OUTCOME DISTRIBUTION =====")

    for outcome in OUTCOMES:

        count = outcome_counts[outcome]

        print(
            f"{outcome}: {count} "
            f"({count / EPISODES:.2%})"
        )

    print("\n===== ACTION DISTRIBUTION =====")

    total_actions = sum(action_counts.values())

    for action in ACTIONS:

        count = action_counts[action]

        print(
            f"{action}: {count} "
            f"({count / total_actions:.2%})"
        )

    return (
        metrics,
        action_counts,
        outcome_counts,
        trajectories_df
    )


# ==========================================
# EVALUATE BOTH AGENTS
# ==========================================

dqn_metrics, dqn_actions, dqn_outcomes, dqn_trajectories = (
    evaluate("DQN")
)

random_metrics, random_actions, random_outcomes, random_trajectories = (
    evaluate("Random")
)


# ==========================================
# COMPARISON TABLE
# ==========================================

comparison = pd.DataFrame([
    dqn_metrics,
    random_metrics
])

comparison.to_csv(
    EVAL_DIR / "comparison.csv",
    index=False
)

print("\n===== FINAL COMPARISON =====")

print(comparison.set_index("Agent").T.round(2))


# ==========================================
# PLOT 1: AVERAGE REWARD
# ==========================================

plt.figure(figsize=(7, 5))

plt.bar(
    ["DQN", "Random"],
    [
        dqn_metrics["Average Reward"],
        random_metrics["Average Reward"]
    ]
)

plt.axhline(0, color="black", linewidth=0.8)

plt.ylabel("Average Reward")
plt.title("DQN vs Random - Average Reward")
plt.tight_layout()

plt.savefig(
    EVAL_DIR / "reward_comparison.png",
    dpi=150
)

plt.close()


# ==========================================
# PLOT 2: ACTION DISTRIBUTION
# ==========================================

x = np.arange(len(ACTIONS))
width = 0.35

dqn_total = sum(dqn_actions.values())
random_total = sum(random_actions.values())

plt.figure(figsize=(10, 5))

plt.bar(
    x - width / 2,
    [
        dqn_actions[a] / dqn_total * 100
        for a in ACTIONS
    ],
    width,
    label="DQN"
)

plt.bar(
    x + width / 2,
    [
        random_actions[a] / random_total * 100
        for a in ACTIONS
    ],
    width,
    label="Random"
)

plt.xticks(x, ACTIONS)

plt.ylabel("Action Frequency (%)")
plt.title("DQN vs Random - Action Distribution")
plt.legend()
plt.tight_layout()

plt.savefig(
    EVAL_DIR / "action_comparison.png",
    dpi=150
)

plt.close()


# ==========================================
# PLOT 3: OUTCOME DISTRIBUTION
# ==========================================

x = np.arange(len(OUTCOMES))

plt.figure(figsize=(12, 6))

plt.bar(
    x - width / 2,
    [
        dqn_outcomes[o] / EPISODES * 100
        for o in OUTCOMES
    ],
    width,
    label="DQN"
)

plt.bar(
    x + width / 2,
    [
        random_outcomes[o] / EPISODES * 100
        for o in OUTCOMES
    ],
    width,
    label="Random"
)

plt.xticks(
    x,
    OUTCOMES,
    rotation=20,
    ha="right"
)

plt.ylabel("Percentage (%)")
plt.title("DQN vs Random - Outcome Comparison")
plt.legend()
plt.tight_layout()

plt.savefig(
    EVAL_DIR / "outcome_comparison.png",
    dpi=150
)

plt.close()


# ==========================================
# EXAMPLE TRAJECTORY
# ==========================================

print("\n===== DQN EXAMPLE TRAJECTORY =====")

example = dqn_trajectories[
    dqn_trajectories["episode"] == 1
]

print(
    example[
        ["step", "action", "reaction", "reward", "outcome"]
    ].to_string(index=False)
)


# ==========================================
# SUCCESSFUL TRAJECTORY
# ==========================================

successful = dqn_trajectories[
    dqn_trajectories["outcome"] == "conversion"
]

if not successful.empty:

    episode_id = successful.iloc[0]["episode"]

    trajectory = dqn_trajectories[
        dqn_trajectories["episode"] == episode_id
    ]

    print("\n===== SUCCESSFUL DQN TRAJECTORY =====")

    print(
        trajectory[
            [
                "step",
                "action",
                "reaction",
                "reward",
                "next_readiness",
                "outcome"
            ]
        ].to_string(index=False)
    )

else:

    print("\nNo successful DQN conversion found.")


print("\nEvaluation completed successfully!")
print(f"Results saved in: {EVAL_DIR}")

