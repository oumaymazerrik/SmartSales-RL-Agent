import argparse
import re
import sys
import shutil
import subprocess
import json

from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[3]

EXPERIMENTS = ROOT / "experiments" / "v3_1"

RUNS_DIR = Path(__file__).resolve().parent / "runs"

SEEDS = [
    42,
    123,
    456,
    789,
    2026
]

AGENTS = {

    "dqn": {
        "module": "train_dqn_v31",
        "model": "dqn_v31_model.pth"
    },

    "ddqn": {
        "module": "train_ddqn_v31",
        "model": "ddqn_v31_model.pth"
    },

    "vpg": {
        "module": "train_vpg_v31",
        "model": "vpg_v31_model.pth"
    },

    "ppo": {
        "module": "train_ppo_v31",
        "model": "ppo_v31_model.pth"
    }
}


# ==========================================
# 2. TRAINING OUTPUT DIRECTORY
# ==========================================

def get_training_dir(seed, agent):

    return (
        RUNS_DIR
        / f"seed_{seed}"
        / "experiments"
        / "v3_1"
        / "results"
        / agent
        / "training"
    )


# ==========================================
# 3. REUSE SEED 42
# ==========================================

def reuse_existing_model(agent):

    source = (
        EXPERIMENTS
        / "results"
        / agent
        / "training"
    )

    destination = get_training_dir(
        42,
        agent
    )

    model_name = AGENTS[agent]["model"]

    if not (source / model_name).exists():

        raise FileNotFoundError(
            source / model_name
        )

    destination.mkdir(
        parents=True,
        exist_ok=True
    )

    files = [

        model_name,

        "config.json",

        "training_history.csv",

        "training_metrics.csv",

        "training_metrics.json",

        "optimization_history.csv"
    ]

    for filename in files:

        source_file = source / filename

        if source_file.exists():

            shutil.copy2(
                source_file,
                destination / filename
            )

    print(
        f"Seed 42 | {agent.upper()} | "
        "Existing model copied successfully"
    )


# ==========================================
# 4. CREATE ISOLATED WORKSPACE
# ==========================================

def prepare_workspace(seed):

    workspace = RUNS_DIR / f"seed_{seed}"

    workspace.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copytree(

        ROOT / "experiments" / "common",

        workspace / "experiments" / "common",

        dirs_exist_ok=True,

        ignore=shutil.ignore_patterns(
            "__pycache__",
            "*.pyc"
        )
    )

    shutil.copytree(

        ROOT / "experiments" / "v3_1",

        workspace / "experiments" / "v3_1",

        dirs_exist_ok=True,

        ignore=shutil.ignore_patterns(
            "results",
            "__pycache__",
            "*.pyc"
        )
    )

    return workspace


# ==========================================
# 5. CONFIGURE RANDOM SEEDS
# ==========================================

def configure_training(
    workspace,
    seed,
    agent
):

    module = AGENTS[agent]["module"]

    script = (
        workspace
        / "experiments"
        / "v3_1"
        / f"{module}.py"
    )

    code = script.read_text(
        encoding="utf-8-sig"
    )

    # Replace network / algorithm seed

    code, count = re.subn(

        r"(?m)^(\s*SEED\s*=\s*)42\b",

        lambda match: (
            match.group(1) + str(seed)
        ),

        code
    )

    if count != 1:

        raise RuntimeError(
            f"Cannot safely replace SEED in {script}"
        )

    # Separate environment training seed ranges.
    # Existing scripts use a base of 100000.

    seed_index = SEEDS.index(seed)

    environment_base = (
        1000000 + seed_index * 20000
    )

    code, count = re.subn(

        r"\b(?:100000|100_000)\b",

        str(environment_base),

        code
    )

    if count == 0:

        raise RuntimeError(
            f"Training environment seed base "
            f"not found in {script}. "
            "Inspect env.reset(seed=...) before continuing."
        )

    script.write_text(
        code,
        encoding="utf-8"
    )

    print(
        f"Algorithm seed: {seed}"
    )

    print(
        "Environment base:",
        environment_base
    )

    return module


# ==========================================
# 6. TRAIN ONE MODEL
# ==========================================

def train_model(seed, agent):

    destination = get_training_dir(
        seed,
        agent
    )

    model_name = AGENTS[agent]["model"]

    success_file = (
        destination / "_SUCCESS.json"
    )

    if seed == 42:

        reuse_existing_model(agent)

        return

    if (
        success_file.exists()
        and (destination / model_name).exists()
        and (destination / "training_history.csv").exists()
    ):

        print(
            f"Seed {seed} | {agent.upper()} | "
            "Already completed - skipped"
        )

        return

    workspace = prepare_workspace(seed)

    module = configure_training(
        workspace,
        seed,
        agent
    )

    destination.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 60)

    print(
        f"TRAINING {agent.upper()} "
        f"WITH SEED {seed}"
    )

    print("=" * 60)

    log_path = destination / "console.log"

    command = [

        sys.executable,

        "-u",

        "-m",

        f"experiments.v3_1.{module}"
    ]

    with open(
        log_path,
        "w",
        encoding="utf-8"
    ) as log_file:

        process = subprocess.Popen(

            command,

            cwd=workspace,

            stdout=subprocess.PIPE,

            stderr=subprocess.STDOUT,

            text=True,

            encoding="utf-8",

            errors="replace"
        )

        for line in process.stdout:

            print(
                line,
                end="",
                flush=True
            )

            log_file.write(line)

            log_file.flush()

        return_code = process.wait()

    if return_code != 0:

        raise RuntimeError(
            f"Training failed: "
            f"{agent}, seed {seed}. "
            f"See {log_path}"
        )

    if not (destination / model_name).exists():

        raise FileNotFoundError(
            destination / model_name
        )

    if not (destination / "training_history.csv").exists():

        raise FileNotFoundError(
            destination / "training_history.csv"
        )

    success_file.write_text(

        json.dumps({

            "agent": agent,

            "seed": seed,

            "status": "completed"

        }, indent=4),

        encoding="utf-8"
    )

    print(
        f"\nTraining completed: "
        f"{agent.upper()} | Seed {seed}"
    )


# ==========================================
# 7. DISPLAY PROGRESS
# ==========================================

def show_progress():

    print("\n===== MULTI-SEED PROGRESS =====")

    completed = 0

    for seed in SEEDS:

        for agent, config in AGENTS.items():

            directory = get_training_dir(
                seed,
                agent
            )

            model_path = (
                directory / config["model"]
            )

            history_path = (
                directory / "training_history.csv"
            )

            success = (
                model_path.exists()
                and history_path.exists()
                and (
                    seed == 42
                    or (directory / "_SUCCESS.json").exists()
                )
            )

            status = (
                "COMPLETED"
                if success
                else "PENDING"
            )

            completed += int(success)

            print(
                f"Seed {seed:4} | "
                f"{agent.upper():5} | "
                f"{status}"
            )

    total = len(SEEDS) * len(AGENTS)

    print(
        f"\nCompleted: {completed}/{total}"
    )

    print(
        f"Progress: "
        f"{completed / total:.2%}"
    )


# ==========================================
# 8. MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        choices=SEEDS
    )

    parser.add_argument(
        "--agent",
        choices=list(AGENTS)
    )

    parser.add_argument(
        "--all",
        action="store_true"
    )

    parser.add_argument(
        "--status",
        action="store_true"
    )

    args = parser.parse_args()

    if args.status:

        show_progress()

        return

    if not args.all and args.seed is None:

        parser.error(
            "Specify --seed or --all or --status"
        )

    selected_seeds = (
        SEEDS
        if args.all
        else [args.seed]
    )

    selected_agents = (
        [args.agent]
        if args.agent
        else list(AGENTS)
    )

    for seed in selected_seeds:

        for agent in selected_agents:

            train_model(
                seed,
                agent
            )

    show_progress()


if __name__ == "__main__":

    main()
