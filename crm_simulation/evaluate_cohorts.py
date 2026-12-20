"""Full-episode evaluation of the frozen V4 PPO on CRM cohorts and rule baseline.

No training, no Salesforce writes. All active CRM snapshots are used as
initial states. Both policies receive the same starting states and RNG seeds.
"""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import torch
from deployment.api.contextual import load_contextual
from experiments.optimization.sales_env_contextual import SalesEnvContextual
from experiments.optimization.sales_env_candidate import ACTIONS,FIELDS
from experiments.optimization.run_contextual import contextual_rules

ROOT=Path(__file__).resolve().parents[1]
COHORTS={"original":ROOT/"crm_simulation/outputs",
         "diverse_v2":ROOT/"crm_simulation/outputs_diverse_v2",
         "diverse_v3":ROOT/"crm_simulation/outputs_diverse_v3"}
OUT=ROOT/"crm_simulation/results"
OUTCOMES=("conversion","churn","timeout","qualified_disqualification","unjustified_disqualification")

def greedy_numpy(model):
    params=[(m.weight.detach().numpy().copy(),m.bias.detach().numpy().copy())
            for m in model.actor if isinstance(m,torch.nn.Linear)]
    def policy(state,step,rng):
        x=state
        for j,(w,b) in enumerate(params):
            x=w@x+b
            if j<len(params)-1: x=np.tanh(x)
        return int(x.argmax())
    return policy

def rollout(env,policy,state,seed):
    obs,_=env.reset(seed=seed,options={"state":state})
    total=cost=0.; counts=np.zeros(5,dtype=int)
    # Greedy and rule policies are deterministic; rng supplied for shared interface.
    rng=np.random.default_rng(seed+1234567)
    for step in range(env.max_steps):
        action=policy(obs,step,rng)
        obs,reward,terminated,truncated,info=env.step(action)
        counts[action]+=1; total+=reward; cost+=info["cost"]
        if terminated or truncated:
            return dict(outcome=info["outcome"],reward=total,cost=cost,steps=step+1,
                **{a:int(counts[i]) for i,a in enumerate(ACTIONS)})
    raise RuntimeError("Environment failed to terminate")

def metric_rows(df,groups):
    rows=[]
    for key,g in df.groupby(groups,sort=False):
        if not isinstance(key,tuple): key=(key,)
        counts=g[list(ACTIONS)].sum()
        eligible=g[g.affordable]
        row=dict(zip(groups,key))
        row.update(episodes=len(g),eligible_episodes=len(eligible),
            **{f"{o}_rate":float(100*(g.outcome==o).mean()) for o in OUTCOMES},
            eligible_conversion_rate=float(100*(eligible.outcome=="conversion").mean()) if len(eligible) else None,
            mean_reward=float(g.reward.mean()),mean_cost=float(g.cost.mean()),mean_steps=float(g.steps.mean()),
            **{f"count_{a}":int(counts[a]) for a in ACTIONS})
        rows.append(row)
    return pd.DataFrame(rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--output",type=Path,default=OUT)
    args=p.parse_args()
    if args.repeats<1: p.error("Positive repeats required")
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    model,meta=load_contextual()
    ppo=greedy_numpy(model)
    all_rows=[]; cohort_counts=[]
    for k,(name,path) in enumerate(COHORTS.items()):
        df=pd.read_csv(path/"crm_initial_states.csv")
        assert df.lead_id.is_unique
        states=df[list(FIELDS)].to_numpy(dtype=np.float32)
        assert np.isfinite(states).all() and ((states>=0)&(states<=1)).all()
        active=states[:,5]>0
        cohort_counts.append(dict(cohort=name,records=len(df),active=int(active.sum()),expired=int((~active).sum())))
        print("START",name,len(df),int(active.sum()),flush=True)
        env=SalesEnvContextual()
        rows=[]
        for i in np.flatnonzero(active):
            lead=df.iloc[i]
            state=states[i]
            for repeat in range(args.repeats):
                seed=int(5000000+k*10000000+i*args.repeats+repeat)
                for policy_name,policy in (("PPO",ppo),("Rule-Based",contextual_rules)):
                    row=rollout(env,policy,state,seed)
                    rows.append(dict(cohort=name,lead_id=lead.lead_id,dataset=lead.dataset,scenario_type=lead.scenario_type,
                        repeat=repeat,seed=seed,policy=policy_name,affordable=bool(state[2]>=.999999),**row))
            if len(rows)%4000==0: print(name,"rollouts",len(rows),flush=True)
        env.close()
        cohort=pd.DataFrame(rows); all_rows.append(cohort)
        cohort.to_csv(args.output/f"{name}_episodes.csv",index=False)
        print(metric_rows(cohort,["cohort","policy"]).to_string(index=False),flush=True)
    df=pd.concat(all_rows,ignore_index=True)
    assert len(df)==sum(c["active"] for c in cohort_counts)*args.repeats*2
    assert not df.duplicated(["cohort","lead_id","repeat","policy"]).any()
    assert (df.groupby(["cohort","lead_id","repeat"]).size()==2).all()
    summary=metric_rows(df,["cohort","policy"])
    by_scenario=metric_rows(df,["cohort","dataset","scenario_type","policy"])
    summary.to_csv(args.output/"episode_summary.csv",index=False)
    by_scenario.to_csv(args.output/"episode_by_scenario.csv",index=False)
    pd.DataFrame(cohort_counts).to_csv(args.output/"cohort_counts.csv",index=False)
    # Aggregate first action distributions from frozen-model snapshots; expired excluded.
    comparisons=[]
    for name,path in COHORTS.items():
        pred=pd.read_csv((ROOT/"experiments/optimization/results/run_contextual_warm_20261220/context_warm_deep/73/crm_predictions.csv") if name=="original" else path/"ppo_crm_predictions.csv")
        active=pred[~pred.expired]
        assert len(active)==next(c["active"] for c in cohort_counts if c["cohort"]==name)
        for a in ACTIONS:
            count=int((active.action==a).sum())
            comparisons.append(dict(cohort=name,action=a,count=count,percent=100*count/len(active)))
    pd.DataFrame(comparisons).to_csv(args.output/"first_action_comparison.csv",index=False)
    overall=metric_rows(df,["policy"])
    overall.to_csv(args.output/"overall_episode_summary.csv",index=False)
    report=dict(model_version=meta["model_version"],seed=meta["training_seed"],repeats=args.repeats,
        cohorts=cohort_counts,total_unique_snapshots=sum(c["records"] for c in cohort_counts),
        total_active_snapshots=sum(c["active"] for c in cohort_counts),total_episodes=len(df),
        metrics=summary.to_dict("records"),overall=overall.to_dict("records"),
        note="Synthetic full episodes, not observed CRM conversions. Expired cycles excluded; time discretized by simulator. Rule and PPO use identical initial states and seeds; budget fixed. Raw PPO, no operational review gates. No retraining.")
    (args.output/"episode_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("COMPLETE",len(df),"episodes",flush=True)
if __name__=="__main__": main()
