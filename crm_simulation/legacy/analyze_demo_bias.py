"""SmartSales-RL-Agent: diagnostic of action concentration in PPO v3.1.

Reads existing synthetic CRM snapshots, PPO inference outputs, and SalesEnvV31.
Does not retrain or modify models, training files, or Salesforce records.

Run (project root): python -m crm_simulation.legacy.analyze_demo_bias
Optional: python -m crm_simulation.legacy.analyze_demo_bias --profiles 150 --rollouts 100
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from experiments.v3_1.sales_env_v31 import SalesEnvV31

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'crm_simulation' / 'outputs'
OUT = ROOT / 'crm_simulation' / 'demo_bias_diagnostic'
STATES = ('engagement', 'interest', 'budget', 'readiness', 'fatigue', 'remaining_time')
ACTIONS = ('Email', 'Call', 'Demo', 'Wait', 'Disqualify')


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Run CRM evaluation first.')
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_joined():
    preds = read_csv(DATA / 'ppo_crm_predictions.csv')
    states = {r['lead_id']: r for r in read_csv(DATA / 'crm_initial_states.csv')}
    combined = []
    for p in preds:
        if p.get('status', 'success') not in ('success', 'ok'):
            continue
        lead = p['lead_id']
        if lead not in states:
            continue
        raw = p.get('action_probabilities_json') or '{}'
        try:
            probabilities = json.loads(raw)
            state = np.array([float(states[lead][k]) for k in STATES], dtype=np.float32)
            dist = {a: float(probabilities[a]) for a in ACTIONS}
        except (ValueError, TypeError, KeyError, json.JSONDecodeError):
            continue
        if not np.all(np.isfinite(state)) or np.min(state) < 0 or np.max(state) > 1:
            continue
        if any(not np.isfinite(v) or v < 0 or v > 1 for v in dist.values()):
            continue
        if not np.isclose(sum(dist.values()), 1, atol=0.002):
            continue
        combined.append({'lead_id': lead, 'scenario_type': p.get('scenario_type', 'standard'),
                         'recommended_action': p['recommended_action'],
                         'state': state, 'probabilities': dist})
    if not combined:
        raise RuntimeError('No valid joined PPO predictions + state records found.')
    return combined


def sample_stratified(records, n, seed):
    """Represent standard and special-case populations, not a statistical population estimator."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for r in records:
        groups[r['scenario_type']].append(r)
    for g in groups.values():
        rng.shuffle(g)
    # At least a few special cases per category; remainder distributed among standard.
    picked = []
    remaining = n
    specials = sorted(k for k in groups if k != 'standard')
    per_special = max(1, min(5, n // max(1, 3 * max(1, len(specials)))))
    for k in specials:
        chunk = groups[k][:min(per_special, remaining)]
        picked.extend(chunk)
        remaining -= len(chunk)
        groups[k] = groups[k][len(chunk):]
    pool = []
    for k, group in groups.items():
        pool.extend(group)
    rng.shuffle(pool)
    picked.extend(pool[:remaining])
    return picked


def run_one_step(state, action_id, seed, env):
    # Reset ensures valid episode bookkeeping and seeds self.np_random.
    env.reset(seed=seed)
    env.state = state.copy()
    env.steps = 0
    env.done = False
    _, reward, terminated, truncated, info = env.step(action_id)
    return float(reward), bool(info.get('conversion')), str(info.get('outcome', 'ongoing'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profiles', type=int, default=150)
    parser.add_argument('--rollouts', type=int, default=100)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    if args.profiles <= 0 or args.rollouts <= 0:
        parser.error('--profiles and --rollouts must be positive')
    OUT.mkdir(parents=True, exist_ok=True)
    records = load_joined()
    selected = sample_stratified(records, min(args.profiles, len(records)), args.seed)
    counts = Counter(r['recommended_action'] for r in records)
    probability_means = {a: float(np.mean([r['probabilities'][a] for r in records])) for a in ACTIONS}
    prob_by_scenario = []
    for scenario in sorted(set(r['scenario_type'] for r in records)):
        subset = [r for r in records if r['scenario_type'] == scenario]
        row = {'scenario_type': scenario, 'n': len(subset)}
        for action in ACTIONS:
            row['mean_probability_' + action.lower()] = round(
                float(np.mean([r['probabilities'][action] for r in subset])), 6)
            row['greedy_count_' + action.lower()] = sum(r['recommended_action'] == action for r in subset)
        prob_by_scenario.append(row)
    write_csv(OUT / 'probabilities_by_scenario.csv', prob_by_scenario, list(prob_by_scenario[0]))

    env = SalesEnvV31()
    results = []
    for pi, record in enumerate(selected):
        for a_id, action in enumerate(ACTIONS):
            rewards, conversions, outcomes = [], [], Counter()
            for rep in range(args.rollouts):
                # Same seed for each action on a given profile/repetition: reproducible.
                run_seed = args.seed + pi * 100003 + rep
                reward, conversion, outcome = run_one_step(record['state'], a_id, run_seed, env)
                rewards.append(reward)
                conversions.append(conversion)
                outcomes[outcome] += 1
            results.append({
                'lead_id': record['lead_id'], 'scenario_type': record['scenario_type'],
                'recommended_action': record['recommended_action'], 'candidate_action': action,
                'policy_probability': round(record['probabilities'][action], 7),
                'mean_one_step_reward': round(float(np.mean(rewards)), 5),
                'std_one_step_reward': round(float(np.std(rewards, ddof=1)) if len(rewards)>1 else 0, 5),
                'one_step_conversion_frequency': round(float(np.mean(conversions)), 5),
                'one_step_churn_count': outcomes.get('churn', 0),
            })
    env.close()
    write_csv(OUT / 'one_step_by_profile_action.csv', results, list(results[0]))
    summary = []
    for action in ACTIONS:
        subset = [r for r in results if r['candidate_action'] == action]
        # Equal profile weight, each with the same rollout count.
        summary.append({
            'action': action,
            'n_profiles': len(subset), 'rollouts_per_profile': args.rollouts,
            'mean_one_step_reward': round(float(np.mean([r['mean_one_step_reward'] for r in subset])), 5),
            'mean_one_step_conversion_frequency': round(float(np.mean([r['one_step_conversion_frequency'] for r in subset])), 5),
            'mean_policy_probability_all_5500': round(probability_means[action], 6),
            'greedy_recommendations_all_5500': counts[action],
        })
    write_csv(OUT / 'action_summary.csv', summary, list(summary[0]))

    plt.figure(figsize=(9, 4.8))
    bars = plt.bar(ACTIONS, [probability_means[a] * 100 for a in ACTIONS])
    plt.ylabel('Average PPO action probability (%)')
    plt.title(f'PPO greedy policy distribution on {len(records):,} CRM snapshots')
    plt.ylim(bottom=0)
    for b, a in zip(bars, ACTIONS):
        plt.text(b.get_x() + b.get_width()/2, b.get_height()+0.5,
                 f'{probability_means[a]*100:.2f}%', ha='center', fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT / '01_mean_policy_probabilities.png', dpi=180)
    plt.close()

    plt.figure(figsize=(9, 4.8))
    ys = [r['mean_one_step_reward'] for r in summary]
    bars = plt.bar(ACTIONS, ys)
    plt.axhline(0, color='gray', linewidth=0.8)
    plt.ylabel('Mean immediate reward (Monte Carlo)')
    plt.title(f'One-step reward on {len(selected)} synthetic states × {args.rollouts} rollouts/action')
    for b, y in zip(bars, ys):
        plt.text(b.get_x() + b.get_width()/2, y + (0.15 if y >= 0 else -0.7),
                 f'{y:.2f}', ha='center', fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT / '02_one_step_reward.png', dpi=180)
    plt.close()

    report = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'source': 'SalesEnvV31 one-step Monte Carlo and /predict/crm policy probabilities',
        'total_valid_predictions': len(records), 'sampled_profiles_for_reward_diagnostic': len(selected),
        'rollouts_per_profile_action': args.rollouts, 'seed': args.seed,
        'greedy_action_counts': dict(counts),
        'mean_action_probabilities': probability_means,
        'mean_immediate_reward_by_action': {r['action']: r['mean_one_step_reward'] for r in summary},
        'limitations': [
            'One-step reward is not a long-horizon expected return or PPO Q-value.',
            'The sample intentionally includes special scenarios, so summary is not an unbiased population average.',
            'A high immediate Demo reward alone does not establish the causal origin of PPO policy concentration.',
            'CRM data and reactions are simulated, not real customer outcomes.',
            'No changes to the environment or model were made.'
        ]
    }
    (OUT / 'diagnostic_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('\n=== PPO DEMO BIAS DIAGNOSTIC ===')
    print(f'Valid predictions: {len(records)}; simulated states: {len(selected)}')
    print(f'Rollouts per action/state: {args.rollouts}')
    for row in summary:
        print(f"{row['action']:12s} greedy={row['greedy_recommendations_all_5500']:4d} "
              f"PPO_mean_p={row['mean_policy_probability_all_5500']:.4f} "
              f"one_step_reward={row['mean_one_step_reward']:+.3f}")
    print('Reports and charts:', OUT)


if __name__ == '__main__':
    main()
