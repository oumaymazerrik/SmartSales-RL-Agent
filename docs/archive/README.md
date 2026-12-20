# Historical material

The older root README is preserved in README_legacy.md.
Historical environments remain in experiments/v1, v2, v3, v3_1, v3_2
and v3_3 for compatibility. Historical multi-seed runs and comparison figures
are now in experiments/legacy/multiseed and experiments/legacy/paper_results.
CRM utilities are in crm_simulation/legacy.

Archived root entrypoints are in compatibility/ for traceability only.
Use canonical module commands from the root, for example:
- python -m crm_simulation.generate_diverse
- python -m crm_simulation.legacy.generate_crm_prospects
- python -m experiments.v3_2.train_ppo_v32
- python -m experiments.legacy.generate_paper_figures

V4 is the only active experiment. V3.1 remains as a rollback API prototype.
Historical output files are preserved, including prior test coverage under
tests/.artifacts. No model or simulation result was removed.
