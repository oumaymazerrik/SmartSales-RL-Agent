# SmartSales RL Agent

## Project Overview

SmartSales RL Agent is a Reinforcement Learning project designed
to optimize commercial decision-making in B2B SaaS environments.

The agent learns to select the most appropriate sales action
based on customer behavior, engagement, interest, budget,
and purchase readiness.

The long-term objective is to integrate the trained agent
with Salesforce CRM to provide intelligent next-best-action
recommendations.

## Objectives

- Model commercial decision-making as a Reinforcement Learning problem.
- Develop a custom Gymnasium environment.
- Train and evaluate Deep Reinforcement Learning algorithms.
- Improve customer conversion through Reward Engineering.
- Identify and mitigate Reward Hacking.
- Compare multiple Reinforcement Learning algorithms.
- Integrate the best-performing agent with Salesforce CRM.

## Technologies

- Python
- PyTorch
- Gymnasium
- NumPy
- Pandas
- Matplotlib
- Git and GitHub
- Salesforce REST API (planned)

## System Architecture

```mermaid
flowchart TD
    A[Salesforce CRM - Planned] --> B[Customer State]
    B --> C[RL Agent]
    C --> D[Sales Action]
    D --> E[Sales Environment]
    E --> F[Reward and Next State]
    F --> G[Replay Buffer]
    G --> H[DQN Training]
    H --> C
    D --> I[Salesforce Recommendations - Planned]
```

## Reinforcement Learning Environment

### State Space

The observation space contains four continuous variables
normalized between 0 and 1.

| State | Description |
|---|---|
| Engagement | Customer interaction level |
| Interest | Customer interest in the product |
| Budget | Customer financial capacity |
| Readiness | Customer purchase readiness |

State space: Continuous, Box(4)

### Action Space

| ID | Action | Description |
|---|---|---|
| 0 | Email | Contact the prospect by email |
| 1 | Call | Contact the prospect by phone |
| 2 | Demo | Present the product |
| 3 | Wait | Wait before contacting the prospect |

Action space: Discrete(4)

### Reward Function

| Action | Version 1 | Version 2 |
|---|---:|---:|
| Useful Email | +0.5 | +0.5 |
| Unnecessary Email | +0.5 | -0.5 |
| Useful Call | +1 | +1 |
| Unnecessary Call | +1 | -1 |
| Successful Demo | +5 | +5 |
| Failed Demo | -2 | -2 |
| Wait | -0.1 | -0.1 |
| Conversion Bonus | +10 | +30 |
| Episode Without Conversion | 0 | -5 |

An episode contains a maximum of 20 actions.

## Deep Q-Network Architecture

The DQN uses a fully connected neural network:

Input (4)
    -> Linear (64)
    -> ReLU
    -> Linear (64)
    -> ReLU
    -> Output (4)

Each output represents the estimated Q-value
of a possible sales action.

## Training Configuration

| Hyperparameter | Value |
|---|---:|
| Training Episodes | 2000 |
| Evaluation Episodes | 1000 |
| Learning Rate | 0.001 |
| Discount Factor | 0.99 |
| Initial Epsilon | 1.0 |
| Minimum Epsilon | 0.01 |
| Epsilon Decay | 0.995 |
| Batch Size | 64 |
| Replay Buffer Capacity | 10000 |
| Target Network Update | 10 episodes |
| Optimizer | Adam |
| Loss Function | Huber Loss |

## Implemented RL Mechanisms

- Epsilon-Greedy exploration
- Experience Replay
- Policy Network
- Target Network
- Bellman Equation
- Backpropagation
- Temporal Difference Learning

## Experimental Results

### Performance Comparison

| Metric | DQN V1 | DQN V2 |
|---|---:|---:|
| Average Reward | 19.27 | 14.32 |
| Maximum Reward | 28.00 | 59.90 |
| Minimum Reward | -40.00 | -45.00 |
| Conversion Rate | 5.00% | 37.10% |
| Average Episode Length | 19.05 | 15.57 |

The simulated conversion rate increased by 32.1 percentage
points after improving the environment and reward function.

Raw reward values are not directly comparable because
the reward function changed between experiments.

### Action Distribution

| Action | DQN V1 | DQN V2 |
|---|---:|---:|
| Email | 0.00% | 25.28% |
| Call | 98.62% | 10.83% |
| Demo | 1.38% | 5.82% |
| Wait | 0.00% | 58.07% |

## Experiment 1 - DQN V1

### Training Curve

![DQN V1 Training](results_v1/training_rewards.png)

### Action Distribution

![DQN V1 Actions](results_v1/action_distribution.png)

### Findings

The first agent selected the Call action in 98.62%
of its decisions.

The agent received positive rewards for repeated calls,
even when customer interest was already at its maximum.

This behavior revealed a Reward Hacking problem.

## Experiment 2 - DQN V2

### Training Curve

![DQN V2 Training](results_v2/training_rewards.png)

### Action Distribution

![DQN V2 Actions](results_v2/action_distribution.png)

### Findings

Reward Engineering significantly improved simulated
customer conversion.

The conversion rate increased from 5% to 37.10%,
while unnecessary calls were reduced.

However, the Wait action became dominant, representing
58.07% of all decisions.

Further environment improvements are required.

## Current Limitations

- Synthetic customer data.
- Deterministic customer transitions.
- Manually designed reward functions.
- Remaining episode time is not observable.
- Customers with insufficient budgets cannot be converted.
- Potential reward exploitation through repeated interactions.
- No validation on real commercial data.
- Salesforce integration is not implemented yet.
- Results are based on individual training runs.

## Project Structure

```text
SmartSales-RL-Agent/
├── sales_env.py
├── dqn.py
├── replay_buffer.py
├── train_dqn.py
├── evaluate_dqn.py
├── dqn_model.pth
├── requirements.txt
├── results_v1/
├── results_v2/
├── .gitignore
└── README.md
```

## Installation

```bash
git clone https://github.com/oumaymazerrik/SmartSales-RL-Agent.git

cd SmartSales-RL-Agent

python -m venv .venv

pip install -r requirements.txt
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

## Usage

### Test the Environment

```bash
python sales_env.py
```

### Test the Neural Network

```bash
python dqn.py
```

### Train the Agent

```bash
python train_dqn.py
```

### Evaluate the Agent

```bash
python evaluate_dqn.py
```

## V3.1 multi-agent experiments

Train the reconstructed Double DQN, Vanilla Policy Gradient (with a learned
value baseline), and PPO implementations from the repository root:

```bash
python -m experiments.v3_1.train_agents ddqn
python -m experiments.v3_1.train_agents vpg
python -m experiments.v3_1.train_agents ppo
python -m experiments.v3_1.benchmark_agents
```

Each training command defaults to 10,000 episodes and writes a checkpoint and
training history to `experiments/v3_1/results/<algorithm>/training/`. The
benchmark uses the committed DQN checkpoint and compares seven policies on
the same 1,000 prospect profiles starting at seed 10000. It exports episode
and trajectory CSVs, action counts, aggregate metrics, and paired episode
results to `experiments/v3_1/results/benchmark/`. Use `--help` on either
command for seed, episode count, and output options. To evaluate the policies
whose checkpoints are already available in the repository:

```bash
python -m experiments.v3_1.benchmark_agents --agents rule_based dqn
```

The historical experiment log recorded 56.93% conversion during PPO
training. Its independent evaluation on 1,000 episodes recorded:

| Policy | Mean reward | Conversion |
| --- | ---: | ---: |
| Rule-Based | 18.31 | 47.50% |
| DQN | 30.36 | 62.00% |
| DDQN | 26.05 | 55.60% |
| VPG Stochastic | 22.28 | 54.10% |
| VPG Greedy | 22.44 | 54.30% |
| PPO Stochastic | 33.08 | 67.10% |
| PPO Greedy | 34.21 | 68.50% |

The original DDQN, VPG, and PPO checkpoints and source files were unavailable.
The table reports historical runs. The reconstructed scripts produce new
checkpoints and metrics when run.

## Project Roadmap

- [x] Project initialization
- [x] Gymnasium environment
- [x] DQN architecture
- [x] Experience Replay
- [x] DQN V1 training and evaluation
- [x] Reward Hacking identification
- [x] Reward Engineering
- [x] DQN V2 training and evaluation
- [x] Sales Environment V3
- [x] Double DQN
- [x] Vanilla Policy Gradient
- [x] PPO
- [x] Multi-algorithm benchmarking
- [ ] Salesforce REST API integration
- [ ] Intelligent sales recommendation dashboard

## Project Status

Work in progress.

## Author

Oumayma Zerrik

Master's Student - Big Data & Internet of Things
