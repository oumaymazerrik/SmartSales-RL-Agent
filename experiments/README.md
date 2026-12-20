# Experiment organization

The **active** environment is `optimization/sales_env_contextual.py` (V4);
`optimization/train_ppo.py` is its configurable PPO trainer and
`optimization/run_contextual.py` reproduces its experiments.
`optimization/results/run_contextual_warm_20261220/` is the validated run.
The exported serving checkpoint is in ../deployment/models/.

Historical experiments (not active):
- `v1/`, `v2/`, `v3/`: early DQN and simulator iterations.
- `v3_1/`: previous DQN/DDQN/VPG/PPO comparative experiments and API rollback model.
- `v3_2/`, `v3_3/`: historical PPO environment experiments and their trainers.
- `optimization/sales_env_candidate.py`: predecessor plus shared interface/constants
  used by contextual V4; kept for reproducibility, not a second deployed candidate.
- `optimization/results/run_20261220_ppo/`: prior candidate evaluation.
- `optimization/results/run_contextual_20261220/`: paused training-from-scratch comparison.

No historical checkpoints or results were deleted. Versioned environment module
paths remain compatible. Historical multi-seed runs and figures are in
legacy/multiseed and legacy/paper_results; shared replay buffer is in common.
For historical utilities, use python -m experiments.legacy.multiseed.evaluate_multiseed
from the project root. Do not retrain these
versions for ordinary use of V4.
