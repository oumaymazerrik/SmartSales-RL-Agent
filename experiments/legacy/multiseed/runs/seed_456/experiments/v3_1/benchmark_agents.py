import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.v3_1.dqn_v31 import DQN
from experiments.v3_1.policy_gradient import ActorCritic, discounted_returns
from experiments.v3_1.rule_based_agent import RuleBasedAgent
from experiments.v3_1.sales_env_v31 import SalesEnvV31
from experiments.v3_1.train_agents import GAMMA, RESULTS


POLICIES = {
    "rule_based": "Rule-Based", "dqn": "DQN", "ddqn": "DDQN",
    "vpg_stochastic": "VPG Stochastic", "vpg_greedy": "VPG Greedy",
    "ppo_stochastic": "PPO Stochastic", "ppo_greedy": "PPO Greedy",
}
PROFILE = ("engagement", "interest", "budget", "readiness", "fatigue", "remaining_time")


def load_policy(name, model_dir, env):
    if name == "rule_based":
        return RuleBasedAgent()
    algorithm = name.split("_")[0]
    model_class = DQN if algorithm in ("dqn", "ddqn") else ActorCritic
    model = model_class(env.observation_space.shape[0], env.action_space.n)
    checkpoint = model_dir / algorithm / "training" / f"{algorithm}_v31_model.pth"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval()


@torch.no_grad()
def choose_action(policy, state, mode, generator):
    if isinstance(policy, RuleBasedAgent):
        return policy.select_action(state), {}
    output = policy(torch.as_tensor(state))
    if isinstance(policy, DQN):
        return output.argmax().item(), {}
    distribution, value = output
    probabilities = distribution.probs
    action = (
        torch.multinomial(probabilities, 1, generator=generator).item()
        if mode.endswith("_stochastic") else probabilities.argmax().item()
    )
    return action, {
        "selected_probability": probabilities[action].item(),
        "entropy": distribution.entropy().item(),
        "state_value": value.item(),
    }


def evaluate(env, policy, mode, episodes, first_seed):
    episode_rows, step_rows = [], []
    for seed in range(first_seed, first_seed + episodes):
        state, _ = env.reset(seed=seed)
        profile = dict(zip(PROFILE, state.copy()))
        generator = torch.Generator().manual_seed(seed)
        trajectory = []
        done = False
        while not done:
            action, diagnostics = choose_action(policy, state, mode, generator)
            state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            trajectory.append({
                "seed": seed, "step": info["step"], "action": info["action"],
                "reaction": info["reaction"], "reward": reward, "outcome": info["outcome"],
                **diagnostics, **{f"next_{key}": value for key, value in zip(PROFILE, state)},
            })
        rewards = [step["reward"] for step in trajectory]
        for row, discounted in zip(trajectory, discounted_returns(rewards, GAMMA)):
            row["discounted_return"] = discounted
        episode_rows.append({
            "seed": seed, **profile, "total_reward": sum(rewards), "steps": len(trajectory),
            "outcome": info["outcome"], "conversion": info["outcome"] == "conversion",
        })
        step_rows.extend(trajectory)
    return pd.DataFrame(episode_rows), pd.DataFrame(step_rows)


def summarize(episodes, steps, action_count):
    reward = episodes["total_reward"]
    eligible = episodes.loc[episodes["budget"] >= 0.30, "conversion"]
    outcome = episodes["outcome"].value_counts(normalize=True) * 100
    metrics = {
        "Average Reward": reward.mean(), "Reward Std": reward.std(ddof=0),
        "Maximum Reward": reward.max(), "Minimum Reward": reward.min(),
        "Conversion Rate": outcome.get("conversion", 0),
        "Eligible Conversion Rate": 100 * eligible.mean() if len(eligible) else np.nan,
        "Churn Rate": outcome.get("churn", 0), "Timeout Rate": outcome.get("timeout", 0),
        "Qualified Disqualification": outcome.get("qualified_disqualification", 0),
        "Unjustified Disqualification": outcome.get("unjustified_disqualification", 0),
        "Average Steps": episodes["steps"].mean(),
    }
    if "entropy" in steps:
        error = steps["discounted_return"] - steps["state_value"]
        return_variance = steps["discounted_return"].var(ddof=0)
        metrics.update({
            "Average Entropy": steps["entropy"].mean(),
            "Initial State Entropy": steps.loc[steps["step"] == 1, "entropy"].mean(),
            "Normalized Entropy": steps["entropy"].mean() / math.log(action_count),
            "Critic MAE": error.abs().mean(),
            "Critic RMSE": np.sqrt((error ** 2).mean()),
            "Critic Explained Variance": 1 - error.var(ddof=0) / return_variance
            if return_variance > 0 else np.nan,
        })
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate SmartSales agents on shared profiles.")
    parser.add_argument("--agents", nargs="+", choices=POLICIES, default=list(POLICIES))
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--model-dir", type=Path, default=RESULTS)
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "benchmark")
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error("episodes must be positive and seed must be nonnegative")
    torch.set_num_threads(1)
    env = SalesEnvV31()
    try:
        policies = {}
        for mode in args.agents:
            try:
                policies[mode] = load_policy(mode, args.model_dir, env)
            except FileNotFoundError as error:
                parser.error(f"Missing checkpoint for {mode}: {error.filename}")
        reference = None
        comparison, paired = {}, {}
        for mode, policy in policies.items():
            episodes, steps = evaluate(env, policy, mode, args.episodes, args.seed)
            profiles = episodes.loc[:, ["seed", *PROFILE]]
            if reference is None:
                reference = profiles
            elif not profiles.equals(reference):
                raise RuntimeError(f"Evaluation profiles differ for {mode}")
            print(f"{POLICIES[mode]}: {len(profiles)} shared evaluation profiles")
            output = args.output_dir / mode
            output.mkdir(parents=True, exist_ok=True)
            episodes.to_csv(output / "episodes.csv", index=False)
            steps.to_csv(output / "trajectories.csv", index=False)
            steps["action"].value_counts().to_csv(output / "actions.csv", header=["count"])
            comparison[POLICIES[mode]] = summarize(episodes, steps, env.action_space.n)
            paired[POLICIES[mode]] = episodes.set_index("seed")[
                ["total_reward", "conversion", "outcome", "steps"]
            ]
        benchmark = pd.DataFrame(comparison)
        benchmark.to_csv(args.output_dir / "comparison.csv", index_label="Metric")
        pd.concat(paired, axis=1).to_csv(args.output_dir / "paired_comparison.csv")
        print(benchmark.round(4).to_string())
    finally:
        env.close()


if __name__ == "__main__":
    main()
