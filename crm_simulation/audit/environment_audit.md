# RL environment audit — SmartSales-RL-Agent

Read-only repository inspection (no training).

## State builder
- File: `deployment/api/state_builder.py`
- Six state variables: engagement, interest, budget, readiness, fatigue, remaining_time
- CRMProspect present: True

## Relevant source files

- `audit_rl_environment.py`
- `deployment/api/state_builder.py`
- `experiments/v1/sales_env.py`
- `experiments/v1/train_dqn.py`
- `experiments/v2/sales_env.py`
- `experiments/v2/train_dqn.py`
- `experiments/v3/sales_env_v3.py`
- `experiments/v3/train_dqn_v3.py`
- `experiments/v3_1/analyze_training_v31.py`
- `experiments/v3_1/evaluate_ppo_v31.py`
- `experiments/v3_1/ppo_v31.py`
- `experiments/v3_1/sales_env_v31.py`
- `experiments/v3_1/train_agents.py`
- `experiments/v3_1/train_ddqn_v31.py`
- `experiments/v3_1/train_dqn_v31.py`
- `experiments/v3_1/train_ppo_v31.py`
- `experiments/v3_1/train_vpg_v31.py`
- `multiseed/runs/seed_123/experiments/v1/sales_env.py`
- `multiseed/runs/seed_123/experiments/v1/train_dqn.py`
- `multiseed/runs/seed_123/experiments/v2/sales_env.py`
- `multiseed/runs/seed_123/experiments/v2/train_dqn.py`
- `multiseed/runs/seed_123/experiments/v3/sales_env_v3.py`
- `multiseed/runs/seed_123/experiments/v3/train_dqn_v3.py`
- `multiseed/runs/seed_123/experiments/v3_1/analyze_training_v31.py`
- `multiseed/runs/seed_123/experiments/v3_1/evaluate_ppo_v31.py`
- `multiseed/runs/seed_123/experiments/v3_1/ppo_v31.py`
- `multiseed/runs/seed_123/experiments/v3_1/sales_env_v31.py`
- `multiseed/runs/seed_123/experiments/v3_1/train_agents.py`
- `multiseed/runs/seed_123/experiments/v3_1/train_ddqn_v31.py`
- `multiseed/runs/seed_123/experiments/v3_1/train_dqn_v31.py`
- `multiseed/runs/seed_123/experiments/v3_1/train_ppo_v31.py`
- `multiseed/runs/seed_123/experiments/v3_1/train_vpg_v31.py`
- `multiseed/runs/seed_2026/experiments/v1/sales_env.py`
- `multiseed/runs/seed_2026/experiments/v1/train_dqn.py`
- `multiseed/runs/seed_2026/experiments/v2/sales_env.py`
- `multiseed/runs/seed_2026/experiments/v2/train_dqn.py`
- `multiseed/runs/seed_2026/experiments/v3/sales_env_v3.py`
- `multiseed/runs/seed_2026/experiments/v3/train_dqn_v3.py`
- `multiseed/runs/seed_2026/experiments/v3_1/analyze_training_v31.py`
- `multiseed/runs/seed_2026/experiments/v3_1/evaluate_ppo_v31.py`
- `multiseed/runs/seed_2026/experiments/v3_1/ppo_v31.py`
- `multiseed/runs/seed_2026/experiments/v3_1/sales_env_v31.py`
- `multiseed/runs/seed_2026/experiments/v3_1/train_agents.py`
- `multiseed/runs/seed_2026/experiments/v3_1/train_ddqn_v31.py`
- `multiseed/runs/seed_2026/experiments/v3_1/train_dqn_v31.py`
- `multiseed/runs/seed_2026/experiments/v3_1/train_ppo_v31.py`
- `multiseed/runs/seed_2026/experiments/v3_1/train_vpg_v31.py`
- `multiseed/runs/seed_456/experiments/v1/sales_env.py`
- `multiseed/runs/seed_456/experiments/v1/train_dqn.py`
- `multiseed/runs/seed_456/experiments/v2/sales_env.py`
- `multiseed/runs/seed_456/experiments/v2/train_dqn.py`
- `multiseed/runs/seed_456/experiments/v3/sales_env_v3.py`
- `multiseed/runs/seed_456/experiments/v3/train_dqn_v3.py`
- `multiseed/runs/seed_456/experiments/v3_1/analyze_training_v31.py`
- `multiseed/runs/seed_456/experiments/v3_1/evaluate_ppo_v31.py`
- `multiseed/runs/seed_456/experiments/v3_1/ppo_v31.py`
- `multiseed/runs/seed_456/experiments/v3_1/sales_env_v31.py`
- `multiseed/runs/seed_456/experiments/v3_1/train_agents.py`
- `multiseed/runs/seed_456/experiments/v3_1/train_ddqn_v31.py`
- `multiseed/runs/seed_456/experiments/v3_1/train_dqn_v31.py`
- `multiseed/runs/seed_456/experiments/v3_1/train_ppo_v31.py`
- `multiseed/runs/seed_456/experiments/v3_1/train_vpg_v31.py`
- `multiseed/runs/seed_789/experiments/v1/sales_env.py`
- `multiseed/runs/seed_789/experiments/v1/train_dqn.py`
- `multiseed/runs/seed_789/experiments/v2/sales_env.py`
- `multiseed/runs/seed_789/experiments/v2/train_dqn.py`
- `multiseed/runs/seed_789/experiments/v3/sales_env_v3.py`
- `multiseed/runs/seed_789/experiments/v3/train_dqn_v3.py`
- `multiseed/runs/seed_789/experiments/v3_1/analyze_training_v31.py`
- `multiseed/runs/seed_789/experiments/v3_1/evaluate_ppo_v31.py`
- `multiseed/runs/seed_789/experiments/v3_1/ppo_v31.py`
- `multiseed/runs/seed_789/experiments/v3_1/sales_env_v31.py`
- `multiseed/runs/seed_789/experiments/v3_1/train_agents.py`
- `multiseed/runs/seed_789/experiments/v3_1/train_ddqn_v31.py`
- `multiseed/runs/seed_789/experiments/v3_1/train_dqn_v31.py`
- `multiseed/runs/seed_789/experiments/v3_1/train_ppo_v31.py`
- `multiseed/runs/seed_789/experiments/v3_1/train_vpg_v31.py`
- `multiseed/train_multiseed.py`
- `tests/test_state_builder.py`

## Candidate RL environment and reward definitions

**`deployment/api/state_builder.py`**: `CRMProspect` (line 7), `StateBuilder` (line 39)
**`experiments/v1/sales_env.py`**: `reset` (line 19), `step` (line 27)
**`experiments/v2/sales_env.py`**: `reset` (line 20), `step` (line 32)
**`experiments/v3/sales_env_v3.py`**: `reset` (line 49), `step` (line 138)
**`experiments/v3_1/sales_env_v31.py`**: `reset` (line 47), `step` (line 170)
**`multiseed/runs/seed_123/experiments/v1/sales_env.py`**: `reset` (line 19), `step` (line 27)
**`multiseed/runs/seed_123/experiments/v2/sales_env.py`**: `reset` (line 20), `step` (line 32)
**`multiseed/runs/seed_123/experiments/v3/sales_env_v3.py`**: `reset` (line 49), `step` (line 138)
**`multiseed/runs/seed_123/experiments/v3_1/sales_env_v31.py`**: `reset` (line 47), `step` (line 170)
**`multiseed/runs/seed_2026/experiments/v1/sales_env.py`**: `reset` (line 19), `step` (line 27)
**`multiseed/runs/seed_2026/experiments/v2/sales_env.py`**: `reset` (line 20), `step` (line 32)
**`multiseed/runs/seed_2026/experiments/v3/sales_env_v3.py`**: `reset` (line 49), `step` (line 138)
**`multiseed/runs/seed_2026/experiments/v3_1/sales_env_v31.py`**: `reset` (line 47), `step` (line 170)
**`multiseed/runs/seed_456/experiments/v1/sales_env.py`**: `reset` (line 19), `step` (line 27)
**`multiseed/runs/seed_456/experiments/v2/sales_env.py`**: `reset` (line 20), `step` (line 32)
**`multiseed/runs/seed_456/experiments/v3/sales_env_v3.py`**: `reset` (line 49), `step` (line 138)
**`multiseed/runs/seed_456/experiments/v3_1/sales_env_v31.py`**: `reset` (line 47), `step` (line 170)
**`multiseed/runs/seed_789/experiments/v1/sales_env.py`**: `reset` (line 19), `step` (line 27)
**`multiseed/runs/seed_789/experiments/v2/sales_env.py`**: `reset` (line 20), `step` (line 32)
**`multiseed/runs/seed_789/experiments/v3/sales_env_v3.py`**: `reset` (line 49), `step` (line 138)
**`multiseed/runs/seed_789/experiments/v3_1/sales_env_v31.py`**: `reset` (line 47), `step` (line 170)
**`tests/test_state_builder.py`**: `test_expected_state` (line 43), `test_state_builder_endpoint` (line 127)

## Training configuration files

- `experiments/v3_1/results/ddqn/training/config.json`: algorithm, environment, seed, episodes, gamma, learning_rate, batch_size, epsilon_start, epsilon_min, epsilon_decay, buffer_capacity, target_update, state_dim, action_dim, architecture, training_seed_start
- `experiments/v3_1/results/dqn/training/config.json` (unreadable JSON)
- `experiments/v3_1/results/ppo/training/config.json`: algorithm, variant, environment, seed, episodes, gamma, gae_lambda, learning_rate, clip_epsilon, rollout_size, minibatch_size, update_epochs, value_coefficient, entropy_coefficient, max_gradient_norm, advantage_normalization, state_dim, action_dim
- `experiments/v3_1/results/vpg/training/config.json`: algorithm, variant, environment, seed, episodes, gamma, learning_rate, max_gradient_norm, architecture, state_dim, action_dim, training_seed_start, optimizer, critic, entropy_regularization, return_normalization
- `multiseed/runs/seed_123/experiments/v3_1/results/ddqn/training/config.json`: algorithm, environment, seed, episodes, gamma, learning_rate, batch_size, epsilon_start, epsilon_min, epsilon_decay, buffer_capacity, target_update, state_dim, action_dim, architecture, training_seed_start
- `multiseed/runs/seed_123/experiments/v3_1/results/dqn/training/config.json`: algorithm, environment, seed, episodes, gamma, learning_rate, batch_size, epsilon_start, epsilon_min, epsilon_decay, buffer_capacity, target_update, state_dim, action_dim
- `multiseed/runs/seed_123/experiments/v3_1/results/ppo/training/config.json`: algorithm, variant, environment, seed, episodes, gamma, gae_lambda, learning_rate, clip_epsilon, rollout_size, minibatch_size, update_epochs, value_coefficient, entropy_coefficient, max_gradient_norm, advantage_normalization, state_dim, action_dim
- `multiseed/runs/seed_123/experiments/v3_1/results/vpg/training/config.json`: algorithm, variant, environment, seed, episodes, gamma, learning_rate, max_gradient_norm, architecture, state_dim, action_dim, training_seed_start, optimizer, critic, entropy_regularization, return_normalization

## CSVs with relevant state fields

- `deployment/validation/baseline_episodes.csv`: `initial_engagement`, `initial_interest`, `initial_budget`, `initial_readiness`, `initial_fatigue`, `initial_remaining_time`
- `deployment/validation/baseline_trajectories.csv`: `engagement`, `next_engagement`, `interest`, `next_interest`, `budget`, `next_budget`, `readiness`, `next_readiness`, `fatigue`, `next_fatigue`, `remaining_time`, `next_remaining_time`
- `deployment/validation/ppo_episodes.csv`: `initial_engagement`, `initial_interest`, `initial_budget`, `initial_readiness`, `initial_fatigue`, `initial_remaining_time`
- `deployment/validation/ppo_trajectories.csv`: `engagement`, `next_engagement`, `interest`, `next_interest`, `budget`, `next_budget`, `readiness`, `next_readiness`, `fatigue`, `next_fatigue`, `remaining_time`, `next_remaining_time`
- `experiments/v3/results/evaluation/dqn_episodes.csv`: `initial_engagement`, `initial_interest`, `initial_budget`, `initial_readiness`, `initial_fatigue`
- `experiments/v3/results/evaluation/dqn_trajectories.csv`: `engagement`, `interest`, `budget`, `readiness`, `fatigue`, `remaining_time`, `next_engagement`, `next_interest`, `next_budget`, `next_readiness`, `next_fatigue`, `next_remaining_time`
- `experiments/v3/results/evaluation/random_episodes.csv`: `initial_engagement`, `initial_interest`, `initial_budget`, `initial_readiness`, `initial_fatigue`
- `experiments/v3/results/evaluation/random_trajectories.csv`: `engagement`, `interest`, `budget`, `readiness`, `fatigue`, `remaining_time`, `next_engagement`, `next_interest`, `next_budget`, `next_readiness`, `next_fatigue`, `next_remaining_time`
- `experiments/v3/results/trajectories.csv`: `engagement`, `interest`, `budget`, `readiness`, `fatigue`, `remaining_time`, `next_engagement`, `next_interest`, `next_budget`, `next_readiness`, `next_fatigue`, `next_remaining_time`
- `experiments/v3_1/results/baseline/episodes.csv`: `initial_engagement`, `initial_interest`, `initial_budget`, `initial_readiness`, `initial_fatigue`
- `experiments/v3_1/results/baseline/successful_trajectory.csv`: `engagement`, `next_engagement`, `interest`, `next_interest`, `budget`, `next_budget`, `readiness`, `next_readiness`, `fatigue`, `next_fatigue`, `remaining_time`, `next_remaining_time`
- `experiments/v3_1/results/baseline/trajectories.csv`: `engagement`, `next_engagement`, `interest`, `next_interest`, `budget`, `next_budget`, `readiness`, `next_readiness`, `fatigue`, `next_fatigue`, `remaining_time`, `next_remaining_time`
- `experiments/v3_1/results/ddqn/evaluation/episodes.csv`: `initial_engagement`, `initial_interest`, `initial_budget`, `initial_readiness`, `initial_fatigue`, `initial_remaining_time`
- `experiments/v3_1/results/ddqn/evaluation/successful_trajectory.csv`: `engagement`, `next_engagement`, `interest`, `next_interest`, `budget`, `next_budget`, `readiness`, `next_readiness`, `fatigue`, `next_fatigue`, `remaining_time`, `next_remaining_time`
- `experiments/v3_1/results/ddqn/evaluation/trajectories.csv`: `engagement`, `next_engagement`, `interest`, `next_interest`, `budget`, `next_budget`, `readiness`, `next_readiness`, `fatigue`, `next_fatigue`, `remaining_time`, `next_remaining_time`
- `experiments/v3_1/results/ddqn/evaluation/unjustified_disqualifications.csv`: `initial_engagement`, `initial_interest`, `initial_budget`, `initial_readiness`, `initial_fatigue`, `initial_remaining_time`
- `experiments/v3_1/results/ddqn/evaluation/unjustified_trajectory.csv`: `engagement`, `next_engagement`, `interest`, `next_interest`, `budget`, `next_budget`, `readiness`, `next_readiness`, `fatigue`, `next_fatigue`, `remaining_time`, `next_remaining_time`
- `experiments/v3_1/results/ddqn/training/training_history.csv`: `initial_budget`
- `experiments/v3_1/results/ddqn/training/trajectories.csv`: `engagement`, `next_engagement`, `interest`, `next_interest`, `budget`, `next_budget`, `readiness`, `next_readiness`, `fatigue`, `next_fatigue`, `remaining_time`, `next_remaining_time`
- `experiments/v3_1/results/dqn/evaluation/episodes.csv`: `initial_engagement`, `initial_interest`, `initial_budget`, `initial_readiness`, `initial_fatigue`
- `experiments/v3_1/results/dqn/evaluation/successful_trajectory.csv`: `engagement`, `next_engagement`, `interest`, `next_interest`, `budget`, `next_budget`, `readiness`, `next_readiness`, `fatigue`, `next_fatigue`, `remaining_time`, `next_remaining_time`
- `experiments/v3_1/results/dqn/evaluation/trajectories.csv`: `engagement`, `next_engagement`, `interest`, `next_interest`, `budget`, `next_budget`, `readiness`, `next_readiness`, `fatigue`, `next_fatigue`, `remaining_time`, `next_remaining_time`
- `experiments/v3_1/results/dqn/evaluation/unjustified_disqualifications.csv`: `initial_engagement`, `initial_interest`, `initial_budget`, `initial_readiness`, `initial_fatigue`
- `experiments/v3_1/results/dqn/evaluation/unjustified_trajectory.csv`: `engagement`, `next_engagement`, `interest`, `next_interest`, `budget`, `next_budget`, `readiness`, `next_readiness`, `fatigue`, `next_fatigue`, `remaining_time`, `next_remaining_time`
- `experiments/v3_1/results/dqn/training/training_history.csv`: `initial_budget`

## Observed training-state distributions
- Exported 57 statistics.
- These describe saved CSVs, not necessarily all training states.

## Required checks before simulation

- Match the PPO training state space.
- Preserve the six state variables and their order.
- Preserve StateBuilder v1.0 formulas.
- Avoid data leakage from final Won/Lost outcomes.
- Clearly label synthetic CRM records.
- Compare simulated states with training distributions.
- Create independent stress-test scenarios.

