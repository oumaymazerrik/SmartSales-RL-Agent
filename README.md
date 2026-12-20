# SmartSales RL Agent

**Contextual Next Best Action for B2B SaaS — PPO + CRM prototype**

SmartSales recommends the next commercial action for a prospect using a
six-variable observable state and a five-action contextual simulator.
The active version is **V4 contextual PPO**, a human-reviewed prototype
trained on synthetic dynamics, not a production sales automation system.

## Architecture

```mermaid
flowchart LR
    A[CRM snapshot: 12 fields] --> B[StateBuilder: 6 variables]
    B --> C[PPO actor: 5 probabilities]
    C --> D[Greedy next action]
    D --> E[Review gate]
    E --> F[Human approval]
    B --> G[Contextual Gymnasium simulator]
    G --> H[Actor-critic PPO training]
    H --> C
```

| State | Meaning |
|---|---|
| Engagement | Interaction level |
| Interest | Product interest |
| Budget | Clipped budget/price ratio; 1 means affordable |
| Readiness | Purchase readiness |
| Fatigue | Contact pressure/recovery |
| Remaining time | Normalized sales-cycle clock |

Actions: **Email, Call, Demo, Wait, Disqualify**. The contextual simulator
uses stochastic reactions, saturating progress, fatigue and action costs;
no action-frequency bonus or forced action quota. The clock is discretized
to at most 20 decisions. The budget is fixed within an episode.

## Active project structure

```text
SmartSales-RL-Agent/
├── experiments/
│   ├── optimization/            # Active V4 environment, PPO training and experiments
│   ├── common/                  # Shared replay buffer
│   ├── legacy/                  # Archived multiseed runs and comparison figures
│   └── v1 ... v3_3/             # Historical, retained for reproducibility
├── crm_simulation/
│   ├── generate_diverse.py      # Configurable dataset generator
│   ├── evaluate_cohorts.py      # Full-episode PPO vs Rule-Based evaluation
│   ├── outputs/                 # Original 5,500 prospects
│   ├── outputs_diverse_v2/      # Diversified 5,500 prospects
│   ├── outputs_diverse_v3/      # Expanded 11,000 prospects
│   ├── results/                # Consolidated evaluation CSV/JSON
│   └── legacy/                 # Original CRM utilities
├── deployment/
│   ├── api/                    # FastAPI v4 and compatible v3.1 endpoints
│   ├── models/                 # Frozen checkpoints and integrity metadata
│   ├── salesforce/             # Local Salesforce-shaped JSON adapter
│   └── validation/contextual/  # Checkpoint selection and fresh validation
├── tests/
├── docs/archive/               # Historical README and archive index
├── requirements.txt
└── README.md
```

Use the **one active V4 environment** in ordinary training and evaluation.
Historical environments are retained in their existing versioned import
paths because the rollback API depends on them. The shared code and
archived multi-seed runs/results are now grouped inside experiments/. The predecessor is also a shared base class for V4.

## Model and training

- Algorithm: PPO-Clip, separate actor and critic, two Tanh layers of 64 units.
- Initialization: behavior cloning on 6,000 synthetic rule-labeled states;
  PPO-only updates thereafter (no imitation loss while training).
- Selected hyperparameters: learning rate 0.00012, gamma 0.99,
  GAE lambda 0.95, clip 0.2, entropy 0.008, potential shaping 8.
- Two screening configurations × two seeds × 35,000 steps; five deep
  runs × 100,000 steps. Total **640,000 training steps**.
- Five deep seeds: 71–75; 500 held-out episodes per seed in the main validation.
- Final gate requires performance/stability and all five actions selected
  by each greedy seed.

### Multi-seed validation (contextual simulator)

| Metric | PPO greedy (mean ± SD) | Rule-Based |
|---|---:|---:|
| Conversion | 55.36% ± 1.35 pp | 45.80% |
| Churn | 0.00% | 2.60% |
| Timeout | 20.84% ± 1.37 pp | 26.80% |
| Unjustified disqualification | 0.00% | 0.00% |

All five greedy seeds used all five actions. The independently exported
seed **73** was selected for fewer ready-lead review flags, not the highest
conversion. On a separate 1,000-episode simulator test, this checkpoint
achieved 52.70% conversion vs 43.90% for the rule baseline, 0.10% churn
vs 3.00%, and 23.40% timeout vs 27.10%.

## CRM benchmark: 22,000 simulated prospects

| Cohort | Standard | Special | Total | Active | Expired | Illustrative activities |
|---|---:|---:|---:|---:|---:|---:|
| Original | 5,000 | 500 | 5,500 | 5,414 | 86 | 33,215 |
| Diverse V2 | 5,000 | 500 | 5,500 | 5,450 | 50 | 26,606 |
| Diverse V3 | 10,000 | 1,000 | 11,000 | 10,900 | 100 | 54,116 |
| **Total** | **20,000** | **2,000** | **22,000** | **21,764** | **236** | **113,937** |

The diverse cohorts contain seven normal segments: cold, engaged but
unqualified, interested, ready-to-buy, hesitant, fatigued and dormant.
Ten stress scenarios cover insufficient budget, budget threshold, urgent
deadline, expired cycle, ready-to-buy, highly interested, over-contacted,
promising but fatigued, silent and contradictory signals. Budget-category
sampling weights are illustrative: 20% insufficient, 15% near-short,
40% sufficient, 25% surplus. Seeds and IDs differ between cohorts.

### First-action recommendations (active prospects only)

| Action | Original (5,414) | Diverse V2 (5,450) | Diverse V3 (10,900) |
|---|---:|---:|---:|
| Email | 585 (10.81%) | 1,367 (25.08%) | 2,844 (26.09%) |
| Call | 550 (10.16%) | 935 (17.16%) | 1,834 (16.83%) |
| Demo | 130 (2.40%) | 757 (13.89%) | 1,424 (13.06%) |
| Wait | 1,131 (20.89%) | 1,045 (19.17%) | 2,168 (19.89%) |
| Disqualify | 3,018 (55.74%) | 1,346 (24.70%) | 2,630 (24.13%) |

The original cohort has 4,077/5,414 unaffordable active prospects (75.30%);
the new V3 cohort has 3,595/10,900 (32.98%). This composition change explains
much of the change in first-action distribution. All three cohorts use
the same frozen model; no action distribution was imposed.

### Complete simulated episodes: 43,528 tests

Each of the 21,764 active CRM snapshots initializes one PPO trajectory
and one rule-baseline trajectory on the **same V4 simulator**, with
matched initial states and seed per pair. Expired cycles are excluded.
The policy is frozen; none of these episodes is training data.

| Cohort | PPO conversion | Rule conversion | PPO eligible conversion | Rule eligible conversion | PPO churn | PPO timeout |
|---|---:|---:|---:|---:|---:|---:|
| Original | 13.34% | 11.54% | 54.00% | 46.75% | 0.02% | 22.18% |
| Diverse V2 | 40.39% | 34.83% | 61.22% | 52.80% | 0.04% | 31.80% |
| Diverse V3 | 40.10% | 34.70% | 59.84% | 51.77% | 0.05% | 32.86% |
| **All cohorts** | **33.51%** | **28.97%** | **59.61%** | **51.52%** | **0.04%** | **29.94%** |

Eligible means the initial budget covers the product price.
Across all episodes, rule churn is 1.84% and rule timeout is 25.42%.
Both policies report zero unjustified disqualifications.
PPO conversion is higher on all three cohorts; it also produces more
timeouts than the rule baseline (and lower average reward on the original
cohort). The rule immediately disqualifies unaffordable leads; PPO can
spend contact steps without conversion, especially near the affordability
threshold. These are unresolved trade-offs, not hidden by aggregation.

See [full summary](crm_simulation/results/episode_summary.csv),
[scenario results](crm_simulation/results/episode_by_scenario.csv),
[first actions](crm_simulation/results/first_action_comparison.csv)
and [audit report](crm_simulation/results/episode_report.json).

## Run locally (Windows PowerShell)

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider
.venv\Scripts\python.exe -m uvicorn deployment.api.main:app --host 127.0.0.1 --port 8001
```

Open http://127.0.0.1:8001/docs. Active routes:
`GET /v4/health`, `GET /v4/model/info`, `POST /v4/predict`,
`POST /v4/predict/crm`. The original v3.1 routes remain available for rollback.

Reproduce the expanded cohort and episode comparison:
```powershell
.venv\Scripts\python.exe -m crm_simulation.generate_diverse --output crm_simulation/outputs_diverse_v3 --seed 20261222 --multiplier 2 --special-per-type 100 --prefix DIV3
.venv\Scripts\python.exe -m crm_simulation.evaluate_cohorts --repeats 1
```

In a second terminal with the local API running, test the mock integration:
```powershell
.venv\Scripts\python.exe -m deployment.salesforce.adapter
```

## Limitations and deployment status

- All prospects, activities and outcomes are synthetic. Results are not
  real observed conversion rates or a claim of calibrated commercial efficacy.
- The first-action recommendations are separate from full-episode outcomes.
  Full episodes use the fixed synthetic V4 environment, with quantized remaining
  time and a single rollout per policy per active lead.
- The two diverse datasets intentionally test an illustrative heterogeneous
  mix; they do not establish the frequency of these cases in real B2B data.
- The budget-near-price case is a documented weakness. Review rules block
  expired cycles and flag risky contacts / ready-lead recommendations.
- Salesforce adapter is a local mock contract only. No live organization has
  been accessed and no records have been modified. Actual field mapping,
  secure authentication and human approval are prerequisites.
- Do not expose the unauthenticated localhost prototype to the internet.

Historical documentation: [archive index](docs/archive/README.md).
Deployment details: [contextual prototype](deployment/CONTEXTUAL_DEPLOYMENT.md).
