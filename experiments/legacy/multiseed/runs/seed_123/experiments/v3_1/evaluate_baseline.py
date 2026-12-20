import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json

from pathlib import Path
from collections import Counter

from experiments.v3_1.sales_env_v31 import SalesEnvV31
from experiments.v3_1.rule_based_agent import RuleBasedAgent


EPISODES = 1000
SEED = 10000

RESULTS_DIR = Path(__file__).resolve().parent / "results" / "baseline"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ACTIONS = ["Email", "Call", "Demo", "Wait", "Disqualify"]

OUTCOMES = [
    "conversion",
    "churn",
    "timeout",
    "qualified_disqualification",
    "unjustified_disqualification"
]

STATE_NAMES = [
    "engagement",
    "interest",
    "budget",
    "readiness",
    "fatigue",
    "remaining_time"
]


def main():

    env = SalesEnvV31()
    agent = RuleBasedAgent()

    episode_logs = []
    trajectory_logs = []

    action_counts = Counter()
    outcome_counts = Counter()

    print("Starting Rule-Based Agent Evaluation...")

    # ==========================================
    # EVALUATION
    # ==========================================

    for episode in range(EPISODES):

        state, _ = env.reset(seed=SEED + episode)

        initial_state = state.copy()

        done = False
        total_reward = 0.0
        steps = 0

        while not done:

            action = agent.select_action(state)

            next_state, reward, terminated, truncated, info = env.step(action)

            done = terminated or truncated

            steps += 1
            total_reward += reward

            action_counts[info["action"]] += 1

            transition = {
                "episode": episode + 1,
                "step": steps,
                "action": info["action"],
                "reaction": info["reaction"],
                "reward": reward,
                "outcome": info["outcome"]
            }

            for i, name in enumerate(STATE_NAMES):

                transition[name] = float(state[i])
                transition[f"next_{name}"] = float(next_state[i])

            trajectory_logs.append(transition)

            state = next_state

        outcome_counts[info["outcome"]] += 1

        episode_logs.append({
            "episode": episode + 1,
            "seed": SEED + episode,
            "total_reward": total_reward,
            "steps": steps,
            "conversion": int(info["conversion"]),
            "churn": int(info["churn"]),
            "outcome": info["outcome"],
            "initial_engagement": float(initial_state[0]),
            "initial_interest": float(initial_state[1]),
            "initial_budget": float(initial_state[2]),
            "initial_readiness": float(initial_state[3]),
            "initial_fatigue": float(initial_state[4])
        })

    env.close()

    # ==========================================
    # SAVE RESULTS
    # ==========================================

    episodes_df = pd.DataFrame(episode_logs)
    trajectories_df = pd.DataFrame(trajectory_logs)

    episodes_df.to_csv(
        RESULTS_DIR / "episodes.csv",
        index=False
    )

    trajectories_df.to_csv(
        RESULTS_DIR / "trajectories.csv",
        index=False
    )

    eligible = episodes_df[
        episodes_df["initial_budget"] >= 0.30
    ]

    metrics = {
        "Agent": "Rule-Based",
        "Episodes": EPISODES,
        "Average Reward": float(episodes_df["total_reward"].mean()),
        "Reward Std": float(episodes_df["total_reward"].std()),
        "Maximum Reward": float(episodes_df["total_reward"].max()),
        "Minimum Reward": float(episodes_df["total_reward"].min()),
        "Conversion Rate": float(episodes_df["conversion"].mean() * 100),
        "Eligible Conversion Rate": float(
            eligible["conversion"].mean() * 100
            if not eligible.empty else 0.0
        ),
        "Churn Rate": float(episodes_df["churn"].mean() * 100),
        "Timeout Rate": outcome_counts["timeout"] / EPISODES * 100,
        "Qualified Disqualification": outcome_counts["qualified_disqualification"] / EPISODES * 100,
        "Unjustified Disqualification": outcome_counts["unjustified_disqualification"] / EPISODES * 100,
        "Average Steps": float(episodes_df["steps"].mean())
    }

    pd.DataFrame([metrics]).to_csv(
        RESULTS_DIR / "metrics.csv",
        index=False
    )

    with open(RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    # ==========================================
    # PRINT METRICS
    # ==========================================

    print("\n===== RULE-BASED BASELINE =====")

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.2f}")
        else:
            print(f"{key}: {value}")

    print("\n===== OUTCOME DISTRIBUTION =====")

    for outcome in OUTCOMES:

        count = outcome_counts[outcome]

        print(f"{outcome}: {count} ({count / EPISODES:.2%})")

    print("\n===== ACTION DISTRIBUTION =====")

    total_actions = sum(action_counts.values())

    for action in ACTIONS:

        count = action_counts[action]

        print(f"{action}: {count} ({count / total_actions:.2%})")

    # ==========================================
    # REWARD DISTRIBUTION
    # ==========================================

    plt.figure(figsize=(10, 5))

    plt.hist(
        episodes_df["total_reward"],
        bins=30,
        edgecolor="black"
    )

    plt.axvline(
        metrics["Average Reward"],
        linestyle="--",
        label="Average Reward"
    )

    plt.xlabel("Total Reward")
    plt.ylabel("Number of Episodes")
    plt.title("Rule-Based - Reward Distribution")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "reward_distribution.png",
        dpi=150
    )

    plt.close()

    # ==========================================
    # ACTION DISTRIBUTION
    # ==========================================

    plt.figure(figsize=(9, 5))

    plt.bar(
        ACTIONS,
        [action_counts[a] / total_actions * 100 for a in ACTIONS]
    )

    plt.ylabel("Frequency (%)")
    plt.title("Rule-Based - Action Distribution")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "action_distribution.png",
        dpi=150
    )

    plt.close()

    # ==========================================
    # OUTCOME DISTRIBUTION
    # ==========================================

    plt.figure(figsize=(12, 6))

    plt.bar(
        OUTCOMES,
        [outcome_counts[o] / EPISODES * 100 for o in OUTCOMES]
    )

    plt.xticks(rotation=20, ha="right")
    plt.ylabel("Percentage (%)")
    plt.title("Rule-Based - Outcome Distribution")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "outcome_distribution.png",
        dpi=150
    )

    plt.close()

    # ==========================================
    # CONVERSION RATE
    # ==========================================

    plt.figure(figsize=(7, 5))

    plt.bar(
        ["All Prospects", "Eligible Prospects"],
        [
            metrics["Conversion Rate"],
            metrics["Eligible Conversion Rate"]
        ]
    )

    plt.ylim(0, 100)
    plt.ylabel("Conversion Rate (%)")
    plt.title("Rule-Based - Conversion Performance")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "conversion_rate.png",
        dpi=150
    )

    plt.close()

    # ==========================================
    # SUCCESSFUL TRAJECTORY
    # ==========================================

    successful = trajectories_df[
        trajectories_df["outcome"] == "conversion"
    ]

    if not successful.empty:

        episode_id = successful.iloc[0]["episode"]

        trajectory = trajectories_df[
            trajectories_df["episode"] == episode_id
        ]

        print("\n===== SUCCESSFUL TRAJECTORY =====")

        print(
            trajectory[[
                "step",
                "action",
                "reaction",
                "reward",
                "next_readiness",
                "outcome"
            ]].round(3).to_string(index=False)
        )

        trajectory.to_csv(
            RESULTS_DIR / "successful_trajectory.csv",
            index=False
        )

    else:

        print("\nNo successful conversion found.")

    print("\nBaseline evaluation completed!")
    print(f"Results saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
