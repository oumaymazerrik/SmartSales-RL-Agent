"""Generate reproducible AIMCE figures and summary from SmartSales RL evaluation CSVs.

Run from the SmartSales-RL-Agent repository root:
    python -m experiments.legacy.generate_paper_figures
"""
from pathlib import Path
import math
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
EVAL = ROOT / 'multiseed' / 'evaluation'
OUT = ROOT / 'paper_results'
BENCHMARK = EVAL / 'statistical_benchmark.csv'
PAIRED = EVAL / 'analysis' / 'paired_tests.csv'
AGENTS = ['Rule-Based', 'DQN', 'DDQN', 'VPG Greedy', 'PPO Greedy']
METRICS = ['Average Reward', 'Conversion Rate', 'Churn Rate', 'Timeout Rate']


def load_data():
    missing = [p for p in [BENCHMARK, PAIRED] if not p.is_file()]
    if missing:
        sys.exit('Missing input file(s):\n' + '\n'.join(map(str, missing)) + '\nRun the script from the project root after copying it there.')
    benchmark = pd.read_csv(BENCHMARK)
    paired = pd.read_csv(PAIRED)
    for col in ['Agent', 'Metric', 'Mean', 'N']:
        if col not in benchmark.columns:
            sys.exit(f'Unexpected benchmark schema. Missing: {col}. Found: {list(benchmark.columns)}')
    for col in ['Metric', 'Candidate', 'Reference', 'Mean Difference', 'CI95 Low', 'CI95 High', 'Exact sign-flip p', 'Holm p (all 8 exact tests)']:
        if col not in paired.columns:
            sys.exit(f'Unexpected paired schema. Missing: {col}. Found: {list(paired.columns)}')
    benchmark['Mean'] = pd.to_numeric(benchmark['Mean'], errors='raise')
    benchmark['N'] = pd.to_numeric(benchmark['N'], errors='raise')
    for col in ['Mean Difference', 'CI95 Low', 'CI95 High', 'Exact sign-flip p', 'Holm p (all 8 exact tests)']:
        paired[col] = pd.to_numeric(paired[col], errors='raise')
    selected = benchmark[benchmark.Agent.isin(AGENTS) & benchmark.Metric.isin(METRICS)].copy()
    if selected.duplicated(['Agent', 'Metric']).any():
        sys.exit('Duplicate Agent/Metric rows found; unable to build deterministic figures.')
    expected = {(a, m) for a in AGENTS for m in METRICS}
    found = set(zip(selected.Agent, selected.Metric))
    if expected != found:
        sys.exit('Missing benchmark rows: ' + str(sorted(expected - found)))
    return selected, paired


def plot_metric(df, metric, filename, ylabel):
    values = [float(df[(df.Agent == a) & (df.Metric == metric)].Mean.iloc[0]) for a in AGENTS]
    fig, ax = plt.subplots(figsize=(9, 5.3))
    bars = ax.bar(AGENTS, values)
    ax.set_ylabel(ylabel)
    ax.set_title(metric + ' — SmartSales RL (multi-seed evaluation)')
    ax.axhline(0, linewidth=0.8, color='gray')
    ax.grid(axis='y', alpha=0.2)
    ax.set_axisbelow(True)
    max_v = max(values)
    ax.set_ylim(0, max_v * 1.23 if max_v else 1)
    for b, val in zip(bars, values):
        label = f'{val:.2f}%' if metric != 'Average Reward' else f'{val:.2f}'
        ax.text(b.get_x() + b.get_width()/2, val + max_v * 0.02, label,
                ha='center', va='bottom', fontsize=10)
    plt.setp(ax.get_xticklabels(), rotation=12, ha='right')
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_paired(paired):
    selected = paired[(paired['Candidate'] == 'PPO Stochastic') &
                      (paired['Reference'].isin(['DQN', 'DDQN', 'VPG Stochastic']))].copy()
    metrics = ['Average Reward', 'Conversion Rate']
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, metric in zip(axes, metrics):
        rows = selected[selected.Metric == metric].set_index('Reference').reindex(['DQN', 'DDQN', 'VPG Stochastic'])
        if rows[['Mean Difference', 'CI95 Low', 'CI95 High']].isna().any().any():
            sys.exit(f'Missing paired test entries for {metric}')
        y = np.arange(len(rows))
        means = rows['Mean Difference'].to_numpy(dtype=float)
        lows = rows['CI95 Low'].to_numpy(dtype=float)
        highs = rows['CI95 High'].to_numpy(dtype=float)
        ax.errorbar(means, y, xerr=np.vstack([means - lows, highs - means]),
                    fmt='o', capsize=5)
        ax.axvline(0, linestyle='--', linewidth=1, color='gray')
        ax.set_yticks(y, rows.index.tolist())
        ax.invert_yaxis()
        ax.set_xlabel('PPO Stochastic − reference' + (' (percentage points)' if metric == 'Conversion Rate' else ''))
        ax.set_title(metric + ' — paired 95% CI')
        ax.grid(axis='x', alpha=0.2)
    fig.suptitle('Exploratory paired confidence intervals (5 seeds)')
    fig.tight_layout()
    fig.savefig(OUT / 'figure_04_paired_confidence_intervals.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def markdown_report(benchmark, paired):
    pivot = benchmark.pivot(index='Agent', columns='Metric', values='Mean').reindex(AGENTS)
    ns = benchmark[benchmark.Metric == 'Average Reward'].set_index('Agent')['N']
    header = '| Agent | N | Average reward | Conversion (%) | Churn (%) | Timeout (%) |\n|---|---:|---:|---:|---:|---:|'
    lines = [header]
    for agent in AGENTS:
        row = pivot.loc[agent]
        lines.append(f'| {agent} | {int(ns[agent])} | {row["Average Reward"]:.2f} | {row["Conversion Rate"]:.2f} | {row["Churn Rate"]:.2f} | {row["Timeout Rate"]:.2f} |')
    table = '\n'.join(lines)
    ppo = pivot.loc['PPO Greedy']
    base = pivot.loc['Rule-Based']
    conv_delta = ppo['Conversion Rate'] - base['Conversion Rate']
    reward_delta = 100 * (ppo['Average Reward'] / base['Average Reward'] - 1)
    methods = paired['Holm p (all 8 exact tests)'].tolist()
    exact_min = paired['Exact sign-flip p'].min()
    holm_min = min(methods)
    text = f'''# SmartSales-RL-Agent — Experimental Results\n\nGenerated from: `experiments/legacy/multiseed/evaluation/statistical_benchmark.csv` and `experiments/legacy/multiseed/evaluation/analysis/paired_tests.csv`.\n\n## Overall performance\n\n{table}\n\n**Notes:** RL results aggregate 5 seeds each, but the Rule-Based baseline has N=1 in this benchmark. Values refer to the simulated B2B sales environment, not real sales results. VPG and PPO shown in greedy mode in this overall table.\n\n## Figures\n\n![Average reward](figure_01_average_reward.png)\n\n![Conversion rate](figure_02_conversion_rate.png)\n\n![Churn and timeout](figure_03_churn_timeout.png)\n\n![Paired 95% confidence intervals](figure_04_paired_confidence_intervals.png)\n\n## Paired statistical comparisons\n\n| Metric | Candidate | Reference | Mean difference | CI95 low | CI95 high | Exact p | Holm-adjusted p |\n|---|---|---|---:|---:|---:|---:|---:|\n'''
    for _, row in paired.iterrows():
        text += f'| {row["Metric"]} | {row["Candidate"]} | {row["Reference"]} | {row["Mean Difference"]:.2f} | {row["CI95 Low"]:.2f} | {row["CI95 High"]:.2f} | {row["Exact sign-flip p"]:.4f} | {row["Holm p (all 8 exact tests)"]:.4f} |\n'
    text += f'''\n## Results and discussion (draft)\n\nIn a simulated B2B sales environment, PPO with greedy action selection obtained the highest observed average reward ({ppo['Average Reward']:.2f}) and conversion rate ({ppo['Conversion Rate']:.2f}%). Relative to the rule-based baseline, the observed conversion rate increased by {conv_delta:.2f} percentage points and the average reward increased by {reward_delta:.2f}%. The PPO results compare favorably with DQN, DDQN, and VPG in these evaluations. In paired comparisons using five seeds, stochastic PPO outperformed each of DQN, DDQN, and stochastic VPG on average reward and conversion rate across all five paired runs. Nevertheless, the smallest exact sign-flip p-value was {exact_min:.4f}, and the smallest Holm-adjusted p-value across the eight reported comparisons was {holm_min:.4f}. Thus, the exact tests did not establish statistical significance at alpha = 0.05 after multiple-comparison correction. These experimental findings are promising but require more independent seeds and external evaluation before drawing robust general conclusions.\n\n**Important limitations:** confidence intervals are those recorded in the CSV and may rely on assumptions; do not call them exact confidence intervals. The rule-based N=1 baseline should not be treated as an equal-seed statistical comparison. Results are simulation-only. PPO Greedy and PPO Stochastic are distinct evaluation policies.\n'''
    (OUT / 'results_and_discussion.md').write_text(text, encoding='utf-8')
    pivot.to_csv(OUT / 'comparison_table.csv', float_format='%.8f')


def main():
    benchmark, paired = load_data()
    OUT.mkdir(parents=True, exist_ok=True)
    plot_metric(benchmark, 'Average Reward', 'figure_01_average_reward.png', 'Average reward')
    plot_metric(benchmark, 'Conversion Rate', 'figure_02_conversion_rate.png', 'Conversion rate (%)')
    # Paired plot showing both outcomes in one figure, with original levels for reproducibility.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric in zip(axes, ['Churn Rate', 'Timeout Rate']):
        vals = [float(benchmark[(benchmark.Agent == a) & (benchmark.Metric == metric)].Mean.iloc[0]) for a in AGENTS]
        bars = ax.bar(AGENTS, vals)
        ax.set_title(metric)
        ax.set_ylabel('Rate (%)')
        ax.grid(axis='y', alpha=0.2)
        ax.set_axisbelow(True)
        ylim = max(vals) * 1.25 if max(vals) else 1
        ax.set_ylim(0, ylim)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + ylim*0.018, f'{v:.2f}%', ha='center', fontsize=8)
        plt.setp(ax.get_xticklabels(), rotation=28, ha='right')
    fig.tight_layout()
    fig.savefig(OUT / 'figure_03_churn_timeout.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    plot_paired(paired)
    markdown_report(benchmark, paired)
    print('SUCCESS: files generated in', OUT)
    for item in sorted(OUT.iterdir()):
        print(' -', item.name)


if __name__ == '__main__':
    main()
