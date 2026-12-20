# CRM simulation and evaluation

Active entrypoints:
- `generate_diverse.py`: configurable diversified synthetic CRM generator,
  normalized states, illustrative activity history and frozen V4 predictions.
- `evaluate_cohorts.py`: complete PPO and rule-policy episodes from each active
  CRM snapshot, using common states and seeds.
- `outputs/`: original 5,500-record cohort (preserved).
- `outputs_diverse_v2/`: 5,500-record diversified cohort (preserved).
- `outputs_diverse_v3/`: expanded 11,000-record diversified cohort.
- `results/`: consolidated full-episode results, per-cohort and per-scenario,
  and first-action comparisons.
- `legacy/`: original CRM generators, validators, v3.1 predictor and diagnosis.
  Old root entrypoints are archived in docs/archive/compatibility. Run the canonical module paths from the project root.

All cohorts contain synthetic data. Budget and profile distributions are
experimental assumptions, not measured B2B distributions. Expired cycles
are not started in the episode evaluator; operational review gates in the
API remain separate from raw policy evaluation.

Run from the repository root:
```powershell
.venv\Scripts\python.exe -m crm_simulation.generate_diverse --output crm_simulation/outputs_diverse_v3 --seed 20261222 --multiplier 2 --special-per-type 100 --prefix DIV3
.venv\Scripts\python.exe -m crm_simulation.evaluate_cohorts --repeats 1
```
