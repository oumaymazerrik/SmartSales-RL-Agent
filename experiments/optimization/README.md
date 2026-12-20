# SmartSales optimization

Experimental only; no deployed FastAPI or Salesforce changes. The six
input fields are retained, but budget now means the clipped price coverage
ratio (1 = affordable). These checkpoints are NOT compatible with the previous
deployment without a validated migration.

## Run (Windows, repository root)
```powershell
.venv\Scripts\python.exe -m pytest tests/test_optimization.py tests/test_sales_env_v32.py tests/test_sales_env_v33.py -q
.venv\Scripts\python.exe -u -m experiments.optimization.run_experiments --phase full --run experiments/optimization/results/run_20261220_ppo --threads 2
```
Use the same --run path to resume after interruption; never run two processes
on the same run. Use a different path for an independent experiment.
--phase smoke and --phase screen stop after the respective phase.
Default budget: 650,000 nominal training transitions; up to three candidates,
one 4,096-step smoke each, two 20,000-step screening seeds each, five
100,000-step deep seeds for at most one selected candidate (632,288 total).
Each rollout saves a resumable latest checkpoint including optimizer, Torch RNG,
environment RNG and partial episode. Completed checkpoints are loaded on resume.
Evaluation scenarios and metrics use the same sparse candidate dynamics;
potential shaping is applied only during training. The two shaped candidates
test entropy only; other PPO hyperparameters are configurable but not exhaustively
searched. Final evaluation seeds are withheld until deep training is complete.

Outputs: results/<run>/baseline.csv, legacy_baselines.json, screening.json,
comparison.csv, multiseed_statistics.csv, dashboard.html, per-seed latest.pt,
history.json, evaluation.json, crm_predictions.csv, crm_scenarios.csv,
crm_diagnostics.json, final_evaluation.json (deep only), robustness.json,
and final_report.json. Logs contain explicit failures, and a rejected candidate
is not a validated production model. CRM activities are synthetic and used
only to join counts, not to infer observed outcomes. Predictions for expired
cycles are flagged; they must not be enacted as contact recommendations.

Final gates (predeclared): average greedy conversion >=25%, churn <=15%,
timeout <=45%, unjustified disqualification <=5%, conversion SD <=10 points,
conversion no more than 5 points below rules, and each seed's unjustified
disqualification <=10%. The thresholds are experimental business proxies;
they are not calibrated to real sales.
