"""Comparable complete-episode evaluations and rule/sequence baselines."""
from collections import Counter
import numpy as np
import pandas as pd
from .sales_env_candidate import ACTIONS, COSTS, PROFILES, SalesEnvCandidate

OUTCOMES = ("conversion","churn","timeout","qualified_disqualification","unjustified_disqualification")
SEQUENCES = {"email_call_demo":[0,1,2],"email_email_call_demo":[0,0,1,2],
             "call_demo":[1,2],"direct_demo":[2,1],"wait_call":[3,1],
             "repeat_email":[0],"repeat_call":[1],"repeat_demo":[2],
             "repeat_wait":[3],"repeat_disqualify":[4]}

def rules(s, budget_cutoff=.999999):
    e,i,b,r,f,t=s
    if b < budget_cutoff: return 4
    if f>.48 and t>.05: return 3
    if i>.68 and r>.60: return 2 if f<.35 else 1
    if e<.45 and i<.60 and t>.15: return 0
    return 1

def evaluate(policy, *, env_factory=SalesEnvCandidate, start=200000, episodes=200,
             profile=None, keep_examples=False, legacy=False):
    env=env_factory()
    rows, examples, action_rewards = [], [], []
    for k in range(episodes):
        seed=start+k
        rng=np.random.default_rng(seed+753181)
        obs,_=env.reset(seed=seed,options={"state":profile} if profile is not None else None)
        if legacy and profile is not None:
            env.state=np.array(profile,np.float32)
            env.steps=20-round(float(profile[5])*20)
            obs=env.state.copy()
        total=cost=0.
        seq=[]; path=[]; probs_entropy=[]
        for step in range(20):
            a=policy(obs,step,rng)
            if isinstance(a,tuple):
                a,probs=a
                probs_entropy.append(float(-np.sum(probs*np.log(np.maximum(probs,1e-12)))))
            before=obs.copy()
            obs,r,terminal,trunc,info=env.step(int(a))
            total+=r; cost+=info.get("cost", env.costs[int(a)] if legacy else COSTS[int(a)])
            seq.append(int(a))
            action_rewards.append((int(a),r))
            if keep_examples and k<3:
                path.append(dict(state=before.tolist(),action=ACTIONS[a],reward=r,next_state=obs.tolist(),outcome=info["outcome"]))
            if terminal or trunc: break
        longest=run=1
        for j in range(1,len(seq)):
            run=run+1 if seq[j]==seq[j-1] else 1
            longest=max(longest,run)
        rows.append(dict(outcome=info["outcome"],reward=total,cost=cost,length=len(seq),
                         longest=longest,entropy=np.mean(probs_entropy) if probs_entropy else np.nan,
                         **{name:seq.count(a) for a,name in enumerate(ACTIONS)}))
        if path: examples.append(dict(seed=seed,trajectory=path))
    env.close()
    df=pd.DataFrame(rows)
    counts=df[list(ACTIONS)].sum()
    result={f"{outcome}_rate":float(100*(df.outcome==outcome).mean()) for outcome in OUTCOMES}
    result.update(mean_reward=float(df.reward.mean()),std_reward=float(df.reward.std(ddof=0)),
                  mean_cost=float(df.cost.mean()),mean_steps=float(df.length.mean()),
                  repeated_rate=float(100*(df.longest>=5).mean()),
                  dominant_action_pct=float(100*counts.max()/counts.sum()),
                  entropy=float(df.entropy.mean()) if df.entropy.notna().any() else None,
                  action_counts={a:int(counts[a]) for a in ACTIONS},
                  reward_by_action={ACTIONS[a]:float(np.mean([r for x,r in action_rewards if x==a])) for a in set(x for x,r in action_rewards)})
    if examples: result["examples"]=examples
    return result

def baseline_suite(factory=SalesEnvCandidate, episodes=120, legacy=False):
    policies={name: (lambda s,t,rng, seq=seq:seq[min(t,len(seq)-1)]) for name,seq in SEQUENCES.items()}
    policies["random"]=lambda s,t,rng:int(rng.integers(5))
    policies["rules"]=lambda s,t,rng:rules(s,.3 if legacy else .999999)
    rows=[]
    for name, policy in policies.items():
        for profile, state in {"mixed":None,**PROFILES}.items():
            m=evaluate(policy,env_factory=factory,episodes=episodes,start=310000,profile=state,legacy=legacy,keep_examples=profile=="cold")
            rows.append(dict(policy=name,profile=profile,**m))
    return rows
