# Contextual action-coverage experiment

This experiment preserves the previous validated candidate and checkpoints. It tests an alternative synthetic transition model with the same six observables, five actions, contact costs, terminal reward and potential-based shaping. The objective is not to make the action distribution uniform. No action mask, frequency bonus or forced action is used during PPO training. The stricter acceptance gate requires each independently trained greedy seed to select every action on a common set of 500 held-out episodes, in addition to conversion/churn/timeout/disqualification and stability criteria.

## Why change the dynamics?
The former model used Call for both qualification and comparatively cheap closure. Its five final greedy policies selected no Email or Demo. In the contextual environment, cold unsolicited calls have lower response probability; Email builds engagement with diminishing returns; Call develops qualification; Demo has a stronger closing probability for mature prospects. Fatigue and time remain visible. A portion of training resets is drawn from jittered synthetic sales stages to ensure exposure to distinct contexts. The former environment is unchanged. The initial profile distribution AND transitions change, so conversion rates cannot be directly interpreted as improvements over the former model.

## Counterfactual rollout preflight
120 common seeds per scenario/action, force only the first action, then follow the same contextual rule continuation. The reported results are synthetic Monte Carlo point estimates, not proof of causal efficacy for actual leads:
- Contradictory profile: Email had highest mean episode reward (+16.01).
- Ready profile: Demo had highest mean reward (+31.83; 93.33% conversion).
- Fatigued profile: Wait had highest mean reward (+12.01).
- No-budget profile: Disqualify had highest mean reward (0).
- Engaged but unqualified profile (.95,.55,1,.35,0,.30), separately tested on 120 seeds starting 1250000: Call +1.09; Email -7.64, Demo -7.96, Wait -4.91, Disqualify -35. These comparisons keep the continuation policy and start fixed.
- Not every cold scenario favors Email first: in the standard cold profile, Wait scored higher with this rule continuation. Do not overstate action separation.

## Run
From the repository root:
```powershell
.venv\Scripts\python.exe -u -m experiments.optimization.run_contextual --phase full --threads 2
```
Resume with the same command after interruption. Never run two processes on the same directory. Check logs with:
```powershell
Get-Content experiments/optimization/results/run_contextual_20261220/pipeline.log -Wait
```
The experiment screens two PPO configurations, two seeds each at 35,000 steps, then deepens one with five independent 100,000-step runs; nominal training budget 640,000 steps. Final report is generated only after the independent deep seeds. The outcome is rejected if any final greedy seed ignores an action or fails the aggregate performance gates. No production or FastAPI changes are made.

## Warm-start experiment (separate run)
The scratch-screen seed 61 at 35,000 steps chose only Demo and Wait on 500
screening episodes (17.4% conversion). The scratch pipeline was paused;
its checkpoints remain resumable. A separate experiment initializes only
the actor by behavior cloning a transparent contextual rule on 6,000
synthetic states, then runs ordinary PPO with no imitation loss. This is
**imitation-initialized PPO**, not PPO from scratch. The rule observations
are synthetic, not actual labels, and evaluation does not use the rule as
an action mask. Selection remains based on held-out PPO evaluation.

Run/resume this experiment:
```powershell
.venv\Scripts\python.exe -u -m experiments.optimization.run_contextual --warm-start --phase full --run experiments/optimization/results/run_contextual_warm_20261220 --threads 2
```

Intermediate seed 61 at 12,288 PPO steps, 200 screening episodes:
41% conversion, 3% churn, 29.5% timeout; action counts Email=83,
Call=359, Demo=453, Wait=445, Disqualify=53. All five selected; one
checkpoint is not a final multiseed validation. Final acceptance requires
all five greedy seeds to cover every action and pass performance gates.
