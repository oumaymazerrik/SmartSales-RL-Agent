import json
import hashlib
import shutil
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime, timezone

from experiments.v3_1.sales_env_v31 import SalesEnvV31
from experiments.v3_1.ppo_v31 import ActorCritic
from experiments.v3_1.rule_based_agent import RuleBasedAgent


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[3]

TRAINING_SEED = 42
TEST_SEED = 30000
EPISODES = 1000
GAMMA = 0.99

torch.set_num_threads(1)

MODEL_PATH = (
    Path(__file__).resolve().parent / "runs/seed_42"
    / "experiments/v3_1/results/ppo/training"
    / "ppo_v31_model.pth"
)

if not MODEL_PATH.exists():

    MODEL_PATH = (
        ROOT / "experiments/v3_1/results/ppo/training"
        / "ppo_v31_model.pth"
    )

OUTPUT = ROOT / "deployment/validation"
EXPORT = ROOT / "deployment/models"

OUTPUT.mkdir(parents=True, exist_ok=True)
EXPORT.mkdir(parents=True, exist_ok=True)

ACTIONS = [
    "Email",
    "Call",
    "Demo",
    "Wait",
    "Disqualify"
]

STATES = [
    "engagement",
    "interest",
    "budget",
    "readiness",
    "fatigue",
    "remaining_time"
]


# ==========================================
# LOAD AND VERIFY MODEL
# ==========================================

model = ActorCritic(6, 5)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )
)

model.eval()
model.requires_grad_(False)

assert all(
    torch.isfinite(p).all().item()
    for p in model.parameters()
)

baseline = RuleBasedAgent()

print("PPO model loaded successfully.")
print("Selected training seed:", TRAINING_SEED)
print("Model path:", MODEL_PATH)


# ==========================================
# MODEL INFERENCE
# ==========================================

@torch.no_grad()
def predict(state):

    tensor = torch.as_tensor(
        state,
        dtype=torch.float32
    )

    probabilities, value = model(tensor)

    action = probabilities.argmax().item()

    return (
        action,
        probabilities.numpy(),
        float(value.item())
    )


# ==========================================
# EVALUATION
# ==========================================

def evaluate(agent_name):

    env = SalesEnvV31()

    episodes = []
    trajectories = []

    for episode in range(EPISODES):

        seed = TEST_SEED + episode

        state, _ = env.reset(seed=seed)

        initial_state = state.copy()

        done = False
        total_reward = 0.0
        transitions = []

        while not done:

            probabilities = None
            value = None

            if agent_name == "PPO Greedy":

                action, probabilities, value = (
                    predict(state)
                )

            else:

                action = baseline.select_action(state)

            next_state, reward, terminated, truncated, info = (
                env.step(action)
            )

            done = terminated or truncated

            total_reward += float(reward)

            row = {
                "agent": agent_name,
                "episode": episode + 1,
                "seed": seed,
                "step": len(transitions) + 1,
                "action": info["action"],
                "reaction": info["reaction"],
                "reward": float(reward),
                "outcome": info["outcome"]
            }

            for i, name in enumerate(STATES):

                row[name] = float(state[i])

                row[f"next_{name}"] = float(
                    next_state[i]
                )

            if probabilities is not None:

                row["state_value"] = value

                row["selected_probability"] = float(
                    probabilities[action]
                )

                for i, name in enumerate(ACTIONS):

                    row[f"prob_{name}"] = float(
                        probabilities[i]
                    )

            transitions.append(row)

            state = next_state

        G = 0.0

        if (
            agent_name == "PPO Greedy"
            and truncated
            and not terminated
        ):
            _, _, G = predict(state)

        for row in reversed(transitions):

            G = row["reward"] + GAMMA * G

            row["discounted_return"] = G

        trajectories.extend(transitions)

        record = {
            "agent": agent_name,
            "episode": episode + 1,
            "seed": seed,
            "total_reward": total_reward,
            "conversion": int(info["conversion"]),
            "churn": int(info["churn"]),
            "outcome": info["outcome"],
            "steps": len(transitions)
        }

        for i, name in enumerate(STATES):

            record[f"initial_{name}"] = float(
                initial_state[i]
            )

        episodes.append(record)

        if (episode + 1) % 100 == 0:

            print(
                f"{agent_name}: "
                f"{episode + 1}/{EPISODES}"
            )

    env.close()

    return (
        pd.DataFrame(episodes),
        pd.DataFrame(trajectories)
    )


# ==========================================
# RUN FINAL TESTS
# ==========================================

baseline_ep, baseline_tr = evaluate("Rule-Based")

ppo_ep, ppo_tr = evaluate("PPO Greedy")


# ==========================================
# VERIFY IDENTICAL PROFILES
# ==========================================

initial_columns = [
    f"initial_{name}"
    for name in STATES
]

assert np.array_equal(
    baseline_ep["seed"],
    ppo_ep["seed"]
)

assert np.allclose(
    baseline_ep[initial_columns],
    ppo_ep[initial_columns]
)

print("\nIdentical initial profiles verified!")


# ==========================================
# SAVE RAW RESULTS
# ==========================================

baseline_ep.to_csv(
    OUTPUT / "baseline_episodes.csv",
    index=False
)

baseline_tr.to_csv(
    OUTPUT / "baseline_trajectories.csv",
    index=False
)

ppo_ep.to_csv(
    OUTPUT / "ppo_episodes.csv",
    index=False
)

ppo_tr.to_csv(
    OUTPUT / "ppo_trajectories.csv",
    index=False
)


# ==========================================
# COMPUTE METRICS
# ==========================================

def compute_metrics(name, episodes):

    eligible = episodes[
        episodes["initial_budget"] >= 0.30
    ]

    return {
        "Agent": name,

        "Episodes": int(len(episodes)),

        "Average Reward": float(
            episodes["total_reward"].mean()
        ),

        "Reward Std": float(
            episodes["total_reward"].std()
        ),

        "Maximum Reward": float(
            episodes["total_reward"].max()
        ),

        "Minimum Reward": float(
            episodes["total_reward"].min()
        ),

        "Conversion Rate": float(
            episodes["conversion"].mean() * 100
        ),

        "Eligible Conversion Rate": float(
            eligible["conversion"].mean() * 100
            if not eligible.empty else 0.0
        ),

        "Churn Rate": float(
            episodes["churn"].mean() * 100
        ),

        "Timeout Rate": float(
            (episodes["outcome"] == "timeout")
            .mean() * 100
        ),

        "Qualified Disqualification": float(
            (
                episodes["outcome"]
                == "qualified_disqualification"
            ).mean() * 100
        ),

        "Unjustified Disqualification": float(
            (
                episodes["outcome"]
                == "unjustified_disqualification"
            ).mean() * 100
        ),

        "Average Steps": float(
            episodes["steps"].mean()
        )
    }


baseline_metrics = compute_metrics(
    "Rule-Based", baseline_ep
)

ppo_metrics = compute_metrics(
    "PPO Greedy", ppo_ep
)

benchmark = pd.DataFrame([
    baseline_metrics,
    ppo_metrics
])

benchmark.to_csv(
    OUTPUT / "final_benchmark.csv",
    index=False
)

print("\n===== FINAL INDEPENDENT VALIDATION =====")

print(
    benchmark.set_index("Agent")
    .T.round(4).to_string()
)


# ==========================================
# PAIRED COMPARISON
# ==========================================

paired = baseline_ep[
    ["seed", "total_reward", "conversion"]
].merge(
    ppo_ep[
        ["seed", "total_reward", "conversion"]
    ],
    on="seed",
    suffixes=("_baseline", "_ppo"),
    validate="one_to_one"
)

paired["reward_difference"] = (
    paired["total_reward_ppo"]
    - paired["total_reward_baseline"]
)

paired.to_csv(
    OUTPUT / "paired_comparison.csv",
    index=False
)

comparison = {
    "Mean Reward Difference": float(
        paired["reward_difference"].mean()
    ),

    "PPO Wins": int(
        (paired["reward_difference"] > 1e-6).sum()
    ),

    "Baseline Wins": int(
        (paired["reward_difference"] < -1e-6).sum()
    ),

    "Ties": int(
        (paired["reward_difference"].abs() <= 1e-6).sum()
    ),

    "Converted Only PPO": int(
        (
            (paired["conversion_ppo"] == 1)
            & (paired["conversion_baseline"] == 0)
        ).sum()
    ),

    "Converted Only Baseline": int(
        (
            (paired["conversion_ppo"] == 0)
            & (paired["conversion_baseline"] == 1)
        ).sum()
    )
}

print("\n===== PAIRED COMPARISON =====")

for key, value in comparison.items():

    print(f"{key}: {value}")


# ==========================================
# CRITIC ANALYSIS
# ==========================================

errors = (
    ppo_tr["discounted_return"]
    - ppo_tr["state_value"]
)

return_variance = float(
    ppo_tr["discounted_return"].var(ddof=0)
)

critic_metrics = {
    "MAE": float(errors.abs().mean()),

    "RMSE": float(
        np.sqrt((errors ** 2).mean())
    ),

    "Explained Variance": float(
        1 - errors.var(ddof=0) / return_variance
    ) if return_variance > 0 else None
}

print("\n===== CRITIC VALIDATION =====")

for key, value in critic_metrics.items():

    print(f"{key}: {value}")


# ==========================================
# ACTION DISTRIBUTION
# ==========================================

action_distribution = pd.DataFrame({

    "Rule-Based": (
        baseline_tr["action"]
        .value_counts(normalize=True)
        .reindex(ACTIONS, fill_value=0) * 100
    ),

    "PPO Greedy": (
        ppo_tr["action"]
        .value_counts(normalize=True)
        .reindex(ACTIONS, fill_value=0) * 100
    )
})

action_distribution.to_csv(
    OUTPUT / "action_distribution.csv"
)

print("\n===== ACTION DISTRIBUTION (%) =====")

print(action_distribution.round(2))


# ==========================================
# FINAL CHARTS
# ==========================================

def save_plot(name):

    plt.tight_layout()

    for extension in ["png", "pdf"]:

        plt.savefig(
            OUTPUT / f"{name}.{extension}",
            dpi=180
        )

    plt.close()


for metric in [
    "Average Reward",
    "Conversion Rate",
    "Churn Rate",
    "Average Steps"
]:

    plt.figure(figsize=(8, 5))

    bars = plt.bar(
        benchmark["Agent"],
        benchmark[metric]
    )

    plt.bar_label(bars, fmt="%.2f")
    plt.ylabel(metric)
    plt.title(f"Final Holdout - {metric}")
    plt.margins(y=0.2)

    save_plot(
        metric.lower().replace(" ", "_")
    )


action_distribution.plot(
    kind="bar",
    figsize=(10, 5)
)

plt.ylabel("Frequency (%)")
plt.title("Final Holdout - Action Distribution")
plt.xticks(rotation=0)

save_plot("action_distribution")


# ==========================================
# SAVE VALIDATION REPORT
# ==========================================

report = {
    "training_seed": TRAINING_SEED,
    "test_seed_start": TEST_SEED,
    "test_seed_end": TEST_SEED + EPISODES - 1,
    "identical_initial_profiles": True,
    "baseline": baseline_metrics,
    "ppo": ppo_metrics,
    "paired_comparison": comparison,
    "critic": critic_metrics
}

with open(
    OUTPUT / "validation_report.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(report, f, indent=4)


# ==========================================
# EXPORT DEPLOYMENT CANDIDATE
# ==========================================

export_path = EXPORT / "ppo_smartsales_v31.pth"

shutil.copy2(
    MODEL_PATH,
    export_path
)

sha256 = hashlib.sha256(
    export_path.read_bytes()
).hexdigest()

metadata = {
    "model_name": "SmartSales PPO V3.1",
    "algorithm": "PPO-Clip",
    "inference_mode": "greedy",
    "training_seed": TRAINING_SEED,
    "model_version": "3.1",
    "deployment_status": "candidate",
    "validation_domain": "simulated prospects",
    "framework": "PyTorch",
    "torch_version": str(torch.__version__),
    "state_dimension": 6,
    "action_dimension": 5,
    "state_features": STATES,
    "state_range": [0.0, 1.0],
    "action_mapping": {
        str(i): name
        for i, name in enumerate(ACTIONS)
    },
    "actor_architecture": [6, 64, 64, 5],
    "critic_architecture": [6, 64, 64, 1],
    "model_file": export_path.name,
    "sha256": sha256,
    "exported_at": datetime.now(
        timezone.utc
    ).isoformat(),
    "validation_metrics": ppo_metrics,
    "limitations": [
        "Trained using simulated prospects",
        "Not validated on real Salesforce data",
        "Recommendations require human supervision"
    ]
}

with open(
    EXPORT / "model_metadata.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(metadata, f, indent=4)


# ==========================================
# VERIFY EXPORTED MODEL
# ==========================================

exported_model = ActorCritic(6, 5)

exported_model.load_state_dict(
    torch.load(
        export_path,
        map_location="cpu",
        weights_only=True
    )
)

exported_model.eval()

with torch.no_grad():

    probe = torch.tensor(
        [0.7, 0.8, 0.9, 0.5, 0.2, 1.0],
        dtype=torch.float32
    )

    original_probs, original_value = model(probe)

    exported_probs, exported_value = (
        exported_model(probe)
    )

    assert torch.allclose(
        original_probs,
        exported_probs
    )

    assert torch.allclose(
        original_value,
        exported_value
    )

print("\n===== MODEL EXPORT =====")

print("Model:", export_path)
print("SHA256:", sha256)
print("Inference equivalence: VERIFIED")
print("Metadata: SAVED")
print("Status: DEPLOYMENT CANDIDATE")

print("\nFinal validation completed successfully!")
print("Results:", OUTPUT)
