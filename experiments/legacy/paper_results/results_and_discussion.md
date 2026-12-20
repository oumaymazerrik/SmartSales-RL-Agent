# SmartSales-RL-Agent — Experimental Results

Generated from: `multiseed/evaluation/statistical_benchmark.csv` and `multiseed/evaluation/analysis/paired_tests.csv`.

## Overall performance

| Agent | N | Average reward | Conversion (%) | Churn (%) | Timeout (%) |
|---|---:|---:|---:|---:|---:|
| Rule-Based | 1 | 17.34 | 46.80 | 0.00 | 24.40 |
| DQN | 5 | 26.40 | 58.94 | 0.18 | 18.50 |
| DDQN | 5 | 26.57 | 58.84 | 0.38 | 14.94 |
| VPG Greedy | 5 | 21.03 | 53.54 | 14.64 | 0.42 |
| PPO Greedy | 5 | 34.07 | 69.62 | 0.00 | 2.34 |

**Notes:** RL results aggregate 5 seeds each, but the Rule-Based baseline has N=1 in this benchmark. Values refer to the simulated B2B sales environment, not real sales results. VPG and PPO shown in greedy mode in this overall table.

## Figures

![Average reward](figure_01_average_reward.png)

![Conversion rate](figure_02_conversion_rate.png)

![Churn and timeout](figure_03_churn_timeout.png)

![Paired 95% confidence intervals](figure_04_paired_confidence_intervals.png)

## Paired statistical comparisons

| Metric | Candidate | Reference | Mean difference | CI95 low | CI95 high | Exact p | Holm-adjusted p |
|---|---|---|---:|---:|---:|---:|---:|
| Average Reward | PPO Stochastic | DQN | 6.95 | 1.94 | 11.96 | 0.0625 | 0.5000 |
| Average Reward | PPO Stochastic | DDQN | 6.77 | 3.79 | 9.76 | 0.0625 | 0.5000 |
| Average Reward | PPO Stochastic | VPG Stochastic | 12.61 | 10.80 | 14.41 | 0.0625 | 0.5000 |
| Average Reward | PPO Greedy | PPO Stochastic | 0.73 | -0.02 | 1.47 | 0.1250 | 0.5000 |
| Conversion Rate | PPO Stochastic | DQN | 9.22 | 2.86 | 15.58 | 0.0625 | 0.5000 |
| Conversion Rate | PPO Stochastic | DDQN | 9.32 | 4.65 | 13.99 | 0.0625 | 0.5000 |
| Conversion Rate | PPO Stochastic | VPG Stochastic | 15.04 | 12.35 | 17.73 | 0.0625 | 0.5000 |
| Conversion Rate | PPO Greedy | PPO Stochastic | 1.46 | 1.05 | 1.87 | 0.0625 | 0.5000 |

## Results and discussion (draft)

In a simulated B2B sales environment, PPO with greedy action selection obtained the highest observed average reward (34.07) and conversion rate (69.62%). Relative to the rule-based baseline, the observed conversion rate increased by 22.82 percentage points and the average reward increased by 96.45%. The PPO results compare favorably with DQN, DDQN, and VPG in these evaluations. In paired comparisons using five seeds, stochastic PPO outperformed each of DQN, DDQN, and stochastic VPG on average reward and conversion rate across all five paired runs. Nevertheless, the smallest exact sign-flip p-value was 0.0625, and the smallest Holm-adjusted p-value across the eight reported comparisons was 0.5000. Thus, the exact tests did not establish statistical significance at alpha = 0.05 after multiple-comparison correction. These experimental findings are promising but require more independent seeds and external evaluation before drawing robust general conclusions.

**Important limitations:** confidence intervals are those recorded in the CSV and may rely on assumptions; do not call them exact confidence intervals. The rule-based N=1 baseline should not be treated as an equal-seed statistical comparison. Results are simulation-only. PPO Greedy and PPO Stochastic are distinct evaluation policies.
