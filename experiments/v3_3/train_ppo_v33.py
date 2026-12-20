"""Train a NEW PPO-Clip agent on SalesEnvV33 without touching v3.1.

Run from project root:
  python -m experiments.v3_3.train_ppo_v33 --steps 100000 --seed 42
  python -m experiments.v3_3.train_ppo_v33 --steps 100000 --seeds 42 43 44 45 46
  python -m experiments.v3_3.train_ppo_v33 --steps 4096 --seed 42 --eval-episodes 30  # smoke test

Required: torch, gymnasium, numpy, matplotlib.
Checkpoints are standalone PyTorch state dicts and are NOT directly loadable
by the existing v3.1 FastAPI deployment without a separate adapter.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from experiments.v3_3.sales_env_v33 import SalesEnvV33

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'experiments' / 'v3_3' / 'results' / 'ppo'
ACTIONS = ('Email', 'Call', 'Demo', 'Wait', 'Disqualify')


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(6, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.policy = nn.Linear(64, 5)
        self.value = nn.Linear(64, 1)

    def forward(self, obs):
        z = self.body(obs)
        return self.policy(z), self.value(z).squeeze(-1)


def evaluate(model, seed, episodes, greedy=True):
    model.eval()
    rewards, outcomes, actions, lengths = [], Counter(), Counter(), []
    env = SalesEnvV33()
    with torch.no_grad():
        for episode in range(episodes):
            obs, _ = env.reset(seed=seed + 100000 + episode)
            total, steps = 0.0, 0
            for _ in range(env.max_steps):
                logits, _ = model(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))
                dist = Categorical(logits=logits)
                action = int(logits.argmax(dim=-1).item()) if greedy else int(dist.sample().item())
                obs, reward, terminated, truncated, info = env.step(action)
                actions[ACTIONS[action]] += 1
                total += reward
                steps += 1
                if terminated or truncated:
                    outcomes[info['outcome']] += 1
                    break
            rewards.append(total)
            lengths.append(steps)
    env.close()
    return {
        'mean_reward': float(np.mean(rewards)),
        'std_reward': float(np.std(rewards, ddof=1)) if episodes > 1 else 0.0,
        'conversion_rate': 100 * outcomes['conversion'] / episodes,
        'churn_rate': 100 * outcomes['churn'] / episodes,
        'timeout_rate': 100 * outcomes['timeout'] / episodes,
        'qualified_disqualification_rate': 100 * outcomes['qualified_disqualification'] / episodes,
        'unjustified_disqualification_rate': 100 * outcomes['unjustified_disqualification'] / episodes,
        'mean_steps': float(np.mean(lengths)),
        'action_counts': dict(actions),
        'outcome_counts': dict(outcomes),
    }


def train(seed, steps, rollout_steps, update_epochs, minibatch, lr, eval_episodes, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))

    model = ActorCritic().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)
    env = SalesEnvV33()
    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    current_reward, current_length = 0.0, 0
    recent_rewards, recent_outcomes = [], []
    episode_history, update_history = [], []
    total_steps, updates, episode_num = 0, 0, 0

    while total_steps < steps:
        horizon = min(rollout_steps, steps - total_steps)
        b_obs, b_actions, b_logp, b_rewards, b_dones, b_values = [], [], [], [], [], []
        for _ in range(horizon):
            with torch.no_grad():
                state = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                logits, value = model(state)
                dist = Categorical(logits=logits)
                action_t = dist.sample()
                action = int(action_t.item())
                logp = float(dist.log_prob(action_t).item())
                val = float(value.item())
            nxt, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            b_obs.append(obs.copy())
            b_actions.append(action)
            b_logp.append(logp)
            b_rewards.append(float(reward))
            b_dones.append(done)
            b_values.append(val)
            total_steps += 1
            current_reward += float(reward)
            current_length += 1
            if done:
                episode_num += 1
                episode_history.append({
                    'seed': seed, 'episode': episode_num, 'step': total_steps,
                    'reward': round(current_reward, 6), 'length': current_length,
                    'outcome': info['outcome']
                })
                recent_rewards.append(current_reward)
                recent_outcomes.append(info['outcome'])
                recent_rewards = recent_rewards[-100:]
                recent_outcomes = recent_outcomes[-100:]
                current_reward, current_length = 0.0, 0
                obs, _ = env.reset()
            else:
                obs = nxt

        with torch.no_grad():
            if b_dones[-1]:
                bootstrap = 0.0
            else:
                bootstrap = float(model(torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))[1].item())
        values = np.array(b_values + [bootstrap], dtype=np.float32)
        advantages = np.zeros(horizon, dtype=np.float32)
        last_adv = 0.0
        for t in reversed(range(horizon)):
            nonterminal = 0.0 if b_dones[t] else 1.0
            delta = b_rewards[t] + 0.99 * values[t+1] * nonterminal - values[t]
            last_adv = delta + 0.99 * 0.95 * nonterminal * last_adv
            advantages[t] = last_adv
        returns = advantages + values[:-1]

        x = torch.as_tensor(np.asarray(b_obs), dtype=torch.float32, device=device)
        a = torch.as_tensor(b_actions, dtype=torch.int64, device=device)
        old_logp = torch.as_tensor(b_logp, dtype=torch.float32, device=device)
        adv = torch.as_tensor(advantages, dtype=torch.float32, device=device)
        ret = torch.as_tensor(returns, dtype=torch.float32, device=device)
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

        model.train()
        entropies, pg_losses, val_losses = [], [], []
        for _ in range(update_epochs):
            perm = torch.randperm(horizon, device=device)
            for inds in perm.split(minibatch):
                logits, pred_value = model(x[inds])
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(a[inds])
                ratio = (new_logp - old_logp[inds]).exp()
                clipped = ratio.clamp(0.8, 1.2)
                pg_loss = -torch.minimum(ratio * adv[inds], clipped * adv[inds]).mean()
                v_loss = 0.5 * (pred_value - ret[inds]).square().mean()
                entropy = dist.entropy().mean()
                loss = pg_loss + 0.5 * v_loss - 0.01 * entropy
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                optimizer.step()
                pg_losses.append(float(pg_loss.item()))
                val_losses.append(float(v_loss.item()))
                entropies.append(float(entropy.item()))
        updates += 1
        mean100 = float(np.mean(recent_rewards)) if recent_rewards else None
        conv100 = (100 * recent_outcomes.count('conversion') / len(recent_outcomes)) if recent_outcomes else None
        update_history.append({
            'seed': seed, 'update': updates, 'step': total_steps,
            'episodes_completed': episode_num,
            'mean_reward_last_100': mean100, 'conversion_last_100': conv100,
            'entropy': float(np.mean(entropies)),
            'policy_loss': float(np.mean(pg_losses)), 'value_loss': float(np.mean(val_losses)),
        })
        print(f'  seed={seed} step={total_steps}/{steps} episodes={episode_num} '
              f'mean100={mean100 if mean100 is not None else float("nan"):.2f} '
              f'conv100={conv100 if conv100 is not None else float("nan"):.1f}% '
              f'entropy={np.mean(entropies):.3f}', flush=True)

    results = {
        'seed': seed, 'steps': total_steps, 'train_episodes': episode_num,
        'eval_greedy': evaluate(model, seed, eval_episodes, greedy=True),
        'eval_stochastic': evaluate(model, seed + 500000, eval_episodes, greedy=False),
    }
    env.close()
    return model, results, episode_history, update_history


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def graph_updates(rows, filename):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for seed in sorted({int(r['seed']) for r in rows}):
        subset = [r for r in rows if int(r['seed']) == seed and r['mean_reward_last_100'] is not None]
        ax.plot([r['step'] for r in subset], [r['mean_reward_last_100'] for r in subset], label=f'seed {seed}')
    ax.set_title('PPO v3.3 — training reward (rolling last 100 episodes)')
    ax.set_xlabel('Environment steps')
    ax.set_ylabel('Mean episode reward')
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(filename, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=100000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--seeds', type=int, nargs='+')
    p.add_argument('--rollout-steps', type=int, default=2048)
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--minibatch', type=int, default=256)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--eval-episodes', type=int, default=300)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = p.parse_args()
    if args.steps < 2 or args.rollout_steps < 2 or args.eval_episodes < 1 or args.epochs < 1 or args.minibatch < 1:
        p.error('steps/rollout-steps must be >=2; episodes/epochs/minibatch >=1')
    seeds = args.seeds if args.seeds else [args.seed]
    if len(set(seeds)) != len(seeds):
        p.error('duplicate seeds')
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA was requested but is unavailable')
    OUT.mkdir(parents=True, exist_ok=True)
    all_updates, all_episodes, summaries = [], [], []
    for seed in seeds:
        print(f'\n=== Training PPO v3.3 seed={seed} ===', flush=True)
        model, result, episodes, updates = train(seed, args.steps, args.rollout_steps, args.epochs,
                                                  args.minibatch, args.lr, args.eval_episodes, args.device)
        checkpoint = OUT / f'ppo_v33_seed_{seed}.pt'
        torch.save({
            'model_state_dict': model.cpu().state_dict(),
            'seed': seed, 'environment': 'SalesEnvV33',
            'network': '6-64-64, 5-action categorical policy + value head',
            'steps': args.steps, 'algorithm': 'PPO-Clip (standalone implementation)',
        }, checkpoint)
        all_updates.extend(updates)
        all_episodes.extend(episodes)
        summaries.append(result)
        write_csv(OUT / f'training_updates_seed_{seed}.csv', updates)
        write_csv(OUT / f'training_episodes_seed_{seed}.csv', episodes)
        print('  checkpoint:', checkpoint)
        print('  greedy evaluation:', result['eval_greedy'])
    (OUT / 'evaluation_summary.json').write_text(json.dumps({
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'environment': 'SalesEnvV33', 'algorithm': 'PPO-Clip standalone',
        'steps_per_seed': args.steps, 'evaluation_episodes_per_seed': args.eval_episodes,
        'note': 'Synthetic environment only; not direct evidence of commercial effectiveness.',
        'results': summaries,
    }, indent=2), encoding='utf-8')
    write_csv(OUT / 'training_updates_all_seeds.csv', all_updates)
    write_csv(OUT / 'training_episodes_all_seeds.csv', all_episodes)
    graph_updates(all_updates, OUT / 'ppo_v33_training_curve.png')
    print('\nDONE. Results folder:', OUT)
    print('v3.1 checkpoints and deployment were not modified.')


if __name__ == '__main__':
    main()
