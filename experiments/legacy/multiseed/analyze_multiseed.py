"""Analyze frozen SmartSales multi-seed evaluations without retraining."""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent / 'evaluation'
OUT = ROOT / 'analysis'
SEEDS = [42, 123, 456, 789, 2026]
AGENTS = ['DQN', 'DDQN', 'VPG Stochastic', 'VPG Greedy', 'PPO Stochastic', 'PPO Greedy']
METRICS = ['Average Reward', 'Conversion Rate', 'Eligible Conversion Rate', 'Churn Rate', 'Timeout Rate', 'Qualified Disqualification', 'Unjustified Disqualification', 'Average Steps']

def save(fig, name):
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(OUT / f'{name}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)

def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    corrected = np.empty(len(p))
    corrected[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return corrected

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / 'per_seed_metrics.csv')
    base = df[df.Agent.eq('Rule-Based')]
    rl = df[df.Agent.isin(AGENTS)]
    assert len(df) == 31 and len(base) == 1 and len(rl) == 30
    assert df['Episodes'].eq(1000).all()
    for agent in AGENTS:
        assert sorted(rl.loc[rl.Agent.eq(agent), 'Training Seed'].tolist()) == SEEDS
    assert np.isfinite(df[METRICS].to_numpy(float)).all()
    summary = []
    for agent in ['Rule-Based'] + AGENTS:
        for metric in METRICS:
            x = df.loc[df.Agent.eq(agent), metric].to_numpy(float)
            n = len(x); mean = x.mean()
            sd = x.std(ddof=1) if n > 1 else np.nan
            half = stats.t.ppf(.975, n-1)*sd/np.sqrt(n) if n > 1 else np.nan
            summary.append(dict(Agent=agent, Metric=metric, N=n, Mean=mean, Std=sd, **{'CI95 Low':mean-half, 'CI95 High':mean+half}))
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / 'summary.csv', index=False)
    for metric, slug in [('Average Reward','reward'),('Conversion Rate','conversion'),('Churn Rate','churn'),('Average Steps','steps'),('Eligible Conversion Rate','eligible_conversion'),('Timeout Rate','timeout')]:
        s = summary[summary.Metric.eq(metric)].sort_values('Mean')
        fig, ax = plt.subplots(figsize=(9, 5))
        for i, row in enumerate(s.to_dict('records')):
            err = None if row['N']==1 else [[row['Mean']-row['CI95 Low']], [row['CI95 High']-row['Mean']]]
            ax.errorbar(row['Mean'], i, xerr=err, fmt='o', capsize=4)
        ax.set_yticks(range(len(s)), s.Agent); ax.set_xlabel(metric); ax.set_title(f'{metric} — mean and 95% t interval'); ax.grid(axis='x', alpha=.2)
        save(fig, f'{slug}_ci95')
        fig, ax = plt.subplots(figsize=(10,5))
        values = [rl.loc[rl.Agent.eq(a),metric].to_numpy() for a in AGENTS]
        ax.boxplot(values, tick_labels=AGENTS) if tuple(map(int, matplotlib.__version__.split('.')[:2])) >= (3,9) else ax.boxplot(values, labels=AGENTS)
        for i,x in enumerate(values,1): ax.scatter(np.full(len(x),i),x,alpha=.75,s=22)
        ax.axhline(float(base[metric].iloc[0]),linestyle='--',label='Rule-Based (single run)'); ax.legend(); ax.set_ylabel(metric); ax.tick_params(axis='x',rotation=20)
        save(fig,f'{slug}_boxplot')
        fig, ax = plt.subplots(figsize=(10,5))
        for a in AGENTS:
            x = rl[rl.Agent.eq(a)].set_index('Training Seed').loc[SEEDS,metric]
            ax.plot(range(5),x,marker='o',label=a)
        ax.axhline(float(base[metric].iloc[0]),linestyle='--',label='Rule-Based'); ax.set_xticks(range(5),SEEDS); ax.set_xlabel('Training seed (categorical)'); ax.set_ylabel(metric); ax.legend(ncol=2); ax.grid(alpha=.2)
        save(fig,f'{slug}_by_seed')
    # Primary family: PPO stochastic vs DQN, DDQN, VPG stochastic on reward.
    # Secondary family: greedy vs stochastic for PPO; conversion comparisons.
    rows=[]
    for metric in ['Average Reward','Conversion Rate']:
        pivot=rl.pivot(index='Training Seed',columns='Agent',values=metric).loc[SEEDS]
        for candidate,ref in [('PPO Stochastic','DQN'),('PPO Stochastic','DDQN'),('PPO Stochastic','VPG Stochastic'),('PPO Greedy','PPO Stochastic')]:
            d=(pivot[candidate]-pivot[ref]).to_numpy(float)
            n=len(d); mean=d.mean(); sd=d.std(ddof=1); half=stats.t.ppf(.975,n-1)*sd/np.sqrt(n)
            null=np.array([abs(np.mean(d*np.asarray(signs))) for signs in product([-1,1],repeat=n)])
            p_exact=float(np.mean(null >= abs(mean)-1e-12))
            p_t=float(stats.ttest_1samp(d,0).pvalue) if sd>0 else np.nan
            rows.append({'Metric':metric,'Candidate':candidate,'Reference':ref,'N':n,'Mean Difference':mean,'CI95 Low':mean-half,'CI95 High':mean+half,'Wins':int((d>0).sum()),'Ties':int((d==0).sum()),'Losses':int((d<0).sum()),'Exact sign-flip p':p_exact,'Paired t p (exploratory)':p_t})
    tests=pd.DataFrame(rows)
    tests['Holm p (all 8 exact tests)']=holm(tests['Exact sign-flip p'])
    tests.to_csv(OUT/'paired_tests.csv',index=False)
    action_cols=[f'Action {a} (%)' for a in ['Email','Call','Demo','Wait','Disqualify']]
    if all(c in df for c in action_cols):
        actions=df.groupby('Agent')[action_cols].mean().reindex(['Rule-Based']+AGENTS)
        actions.columns=['Email','Call','Demo','Wait','Disqualify']; actions.to_csv(OUT/'action_distribution.csv')
        ax=actions.plot.bar(stacked=True,figsize=(10,5)); ax.set_ylabel('Mean action share (%)'); ax.tick_params(axis='x',rotation=20); ax.legend(ncol=5,loc='upper center',bbox_to_anchor=(.5,1.15)); save(ax.figure,'action_distribution')
    print('\n===== MULTI-SEED SUMMARY =====')
    print(summary.pivot(index='Agent',columns='Metric',values='Mean')[['Average Reward','Conversion Rate','Churn Rate','Average Steps']].sort_values('Average Reward',ascending=False).round(4).to_string())
    print('\n===== PAIRED TESTS (EXPLORATORY) =====')
    print(tests.round(5).to_string(index=False))
    print('\nWith five pairs, the smallest two-sided exact sign-flip p is 0.0625.')
    print('Intervals reflect training-run variability on the fixed simulated test cohort.')
    print('Analysis completed. Results:',OUT)

if __name__=='__main__':
    main()
