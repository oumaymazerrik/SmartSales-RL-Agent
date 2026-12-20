"""Evaluate frozen SmartSales V3.1 models on a shared unseen seed range."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.v3_1.sales_env_v31 import SalesEnvV31
from experiments.v3_1.dqn_v31 import DQN
from experiments.v3_1.vpg_v31 import PolicyNetwork
from experiments.v3_1.ppo_v31 import ActorCritic
from experiments.v3_1.rule_based_agent import RuleBasedAgent

SEEDS = [42, 123, 456, 789, 2026]
TEST_SEEDS = range(20000, 21000)
ACTIONS = ['Email', 'Call', 'Demo', 'Wait', 'Disqualify']
STATES = ['engagement', 'interest', 'budget', 'readiness', 'fatigue', 'remaining_time']
CLASSES = {'dqn': DQN, 'ddqn': DQN, 'vpg': PolicyNetwork, 'ppo': ActorCritic}
OUT = Path(__file__).resolve().parent / 'evaluation'
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)


def load(agent, seed):
    folder = Path(__file__).resolve().parent / 'runs' / f'seed_{seed}' / 'experiments' / 'v3_1' / 'results' / agent / 'training'
    path = folder / f'{agent}_v31_model.pth'
    if not path.is_file() and seed == 42:
        folder = ROOT / 'experiments' / 'v3_1' / 'results' / agent / 'training'
        path = folder / f'{agent}_v31_model.pth'
    if seed != 42 and not (folder / '_SUCCESS.json').is_file():
        raise RuntimeError(f'Unvalidated run: {folder}')
    history = pd.read_csv(folder / 'training_history.csv')
    if len(history) != 10000 or history['episode'].nunique() != 10000:
        raise RuntimeError(f'Incomplete history: {folder}')
    config = folder / 'config.json'
    if config.exists():
        with config.open(encoding='utf-8-sig') as f:
            cfg = json.load(f)
        if 'seed' in cfg and int(cfg['seed']) != seed:
            raise RuntimeError(f'Wrong training seed: {folder}')
    model = CLASSES[agent](6, 5)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    if not all(torch.isfinite(p).all().item() for p in model.parameters()):
        raise RuntimeError(f'Non-finite weights: {path}')
    model.eval().requires_grad_(False)
    return model


@torch.no_grad()
def evaluate(agent, mode, seed, model):
    env = SalesEnvV31()
    episodes, transitions = [], []
    for test_seed in TEST_SEEDS:
        torch.manual_seed(42 + test_seed - 20000)
        state, _ = env.reset(seed=test_seed)
        initial = state.copy()
        done, total, steps = False, 0.0, 0
        while not done:
            entropy = None
            if agent == 'baseline':
                action = int(model.select_action(state))
            else:
                x = torch.as_tensor(state, dtype=torch.float32)
                if agent in ('dqn', 'ddqn'):
                    action = int(model(x).argmax().item())
                else:
                    p = model(x)
                    if agent == 'ppo':
                        p, _ = p
                    dist = Categorical(probs=p)
                    entropy = float(dist.entropy().item())
                    action = int(dist.sample().item() if mode == 'stochastic' else p.argmax().item())
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total += float(reward)
            steps += 1
            transitions.append(dict(seed=test_seed, step=steps, action=info['action'], reaction=info['reaction'], reward=float(reward), outcome=info['outcome'], entropy=entropy, **{k: float(v) for k,v in zip(STATES,state)}, **{f'next_{k}':float(v) for k,v in zip(STATES,next_state)}))
            state = next_state
        episodes.append(dict(seed=test_seed, total_reward=total, steps=steps, conversion=int(info['conversion']), churn=int(info['churn']), outcome=info['outcome'], **{f'initial_{k}':float(v) for k,v in zip(STATES,initial)}))
    env.close()
    ep, tr = pd.DataFrame(episodes), pd.DataFrame(transitions)
    eligible = ep[ep.initial_budget >= 0.30]
    if eligible.empty:
        raise RuntimeError('No eligible prospects')
    label = 'Rule-Based' if agent == 'baseline' else agent.upper() + (f' {mode.title()}' if agent in ('vpg','ppo') else '')
    folder = OUT / (f'seed_{seed}' if seed is not None else 'baseline') / (f'{agent}_{mode}')
    folder.mkdir(parents=True, exist_ok=True)
    ep.to_csv(folder/'episodes.csv', index=False)
    tr.to_csv(folder/'trajectories.csv', index=False)
    m = {'Agent':label, 'Training Seed':seed, 'Episodes':len(ep), 'Average Reward':float(ep.total_reward.mean()), 'Reward Std':float(ep.total_reward.std()), 'Conversion Rate':float(ep.conversion.mean()*100), 'Eligible Conversion Rate':float(eligible.conversion.mean()*100), 'Churn Rate':float(ep.churn.mean()*100), 'Average Steps':float(ep.steps.mean())}
    for key, outcome in [('Timeout Rate','timeout'),('Qualified Disqualification','qualified_disqualification'),('Unjustified Disqualification','unjustified_disqualification')]:
        m[key] = float(ep.outcome.eq(outcome).mean()*100)
    for action in ACTIONS:
        m[f'Action {action} (%)'] = float(tr.action.eq(action).mean()*100)
    if agent in ('ppo','vpg'):
        m['Average Entropy'] = float(tr.entropy.mean())
    (folder/'metrics.json').write_text(json.dumps(m, indent=2, allow_nan=False), encoding='utf-8')
    print(f'{label} | seed={seed} | reward={m["Average Reward"]:.2f} | conversion={m["Conversion Rate"]:.2f}% | churn={m["Churn Rate"]:.2f}%', flush=True)
    return m, ep


def main():
    base, ref = evaluate('baseline','rule',None,RuleBasedAgent())
    rows = [base]
    cols = ['initial_'+s for s in STATES]
    for seed in SEEDS:
        for agent in CLASSES:
            model = load(agent, seed)
            for mode in (('stochastic','greedy') if agent in ('vpg','ppo') else ('greedy',)):
                m, ep = evaluate(agent, mode, seed, model)
                if not np.array_equal(ep.seed, ref.seed) or not np.allclose(ep[cols], ref[cols], rtol=0, atol=1e-7):
                    raise RuntimeError(f'Profile mismatch: {agent} {seed} {mode}')
                rows.append(m)
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'per_seed_metrics.csv', index=False)
    metrics = ['Average Reward','Conversion Rate','Eligible Conversion Rate','Churn Rate','Timeout Rate','Qualified Disqualification','Unjustified Disqualification','Average Steps']
    summary = []
    for agent, group in df.groupby('Agent', sort=False):
        for metric in metrics:
            v = group[metric].to_numpy(dtype=float)
            n = len(v)
            mean = float(v.mean())
            sd = float(v.std(ddof=1)) if n > 1 else None
            half = 2.7764451052*sd/np.sqrt(n) if n == 5 else None
            summary.append({'Agent':agent,'Metric':metric,'N':n,'Mean':mean,'Std':sd,'CI95 Low':mean-half if half is not None else None,'CI95 High':mean+half if half is not None else None})
    result = pd.DataFrame(summary)
    result.to_csv(OUT/'statistical_benchmark.csv', index=False)
    print('\n===== MULTI-SEED BENCHMARK (MEANS) =====')
    print(result.pivot(index='Agent',columns='Metric',values='Mean')[['Average Reward','Conversion Rate','Churn Rate','Average Steps']].sort_values('Average Reward',ascending=False).round(4).to_string())
    print('\n===== REWARD: INTER-SEED VARIABILITY =====')
    print(result[result.Metric.eq('Average Reward')].drop(columns='Metric').round(4).to_string(index=False))
    print('\n===== CONVERSION: INTER-SEED VARIABILITY =====')
    print(result[result.Metric.eq('Conversion Rate')].drop(columns='Metric').round(4).to_string(index=False))
    print('\nAll 31 evaluations completed; identical initial profiles verified.')
    print('Results:',OUT)

if __name__ == '__main__':
    main()
