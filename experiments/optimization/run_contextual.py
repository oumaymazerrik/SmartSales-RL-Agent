"""Bounded experiment requiring meaningful coverage of all five greedy actions."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from gymnasium.utils.env_checker import check_env
from .sales_env_candidate import SalesEnvCandidate,ACTIONS
from .sales_env_contextual import SalesEnvContextual,PROFILES
from .test_policies import evaluate
from .train_ppo import train,policy_for
from .evaluate_models import evaluate_crm
from .visualize_results import visualize
from .run_experiments import summary,score,meets,save

ROOT=Path(__file__).resolve().parent
CONFIGS=[
    dict(name="context_potential",environment="contextual",shaping=8,lr=.0003,entropy=.01),
    dict(name="context_explore",environment="contextual",shaping=8,lr=.0003,entropy=.035),
]
# Two screening seeds x two configs x 35k, five independent deep seeds x100k.
BUDGET=650000
SCREEN_SEEDS=(61,62)
DEEP_SEEDS=(71,72,73,74,75)
SCREEN_START=1500000
FINAL_START=2500000
THRESHOLDS=dict(conversion_rate=25,churn_rate=15,timeout_rate=45,unjustified_disqualification_rate=5)

def contextual_rules(s,t,rng):
    e,i,b,r,f,remaining=s
    if b<.999999: return 4
    if f>.49 and remaining>.05: return 3
    if i>.62 and r>.55: return 2
    if e<.50 and remaining>.10: return 0
    return 1

def counterfactuals(run):
    """Force one action, then use a common continuation policy for the rest."""
    rows=[]
    for cls in (SalesEnvCandidate,SalesEnvContextual):
        for profile,state in PROFILES.items():
            for a in range(5):
                m=evaluate(lambda s,t,rng,a=a: a if t==0 else contextual_rules(s,t,rng),
                           env_factory=cls,profile=state,episodes=120,start=1200000)
                rows.append(dict(environment=cls.__name__,profile=profile,first_action=ACTIONS[a],**m))
    df=pd.json_normalize(rows)
    df.to_csv(run/"counterfactuals.csv",index=False)
    save(run/"counterfactuals.json",rows)
    best=df.loc[df.groupby(["environment","profile"])["mean_reward"].idxmax(),
                ["environment","profile","first_action","mean_reward","conversion_rate"]]
    best.to_csv(run/"counterfactual_best.csv",index=False)
    print(best.to_string(index=False),flush=True)
    return rows

def coverage(m):
    return {a:int(m["action_counts"].get(a,0)) for a in ACTIONS}

def evaluate_contexts(pol,start,episodes=80):
    rows=[]
    for name,state in PROFILES.items():
        rng=np.random.default_rng(start)
        action=pol(np.asarray(state,dtype=np.float32),0,rng)
        action=action[0] if isinstance(action,tuple) else action
        m=evaluate(pol,env_factory=SalesEnvContextual,profile=state,start=start,episodes=episodes)
        rows.append(dict(profile=name,first_action=ACTIONS[action],**m))
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,default=ROOT/"results"/"run_contextual_20261220")
    p.add_argument("--phase",choices=["preflight","screen","full"],default="full")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--warm-start",action="store_true")
    a=p.parse_args(); run=a.run; run.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(max(1,min(a.threads,4)))
    check_env(SalesEnvContextual(),skip_render_check=True)
    configs=CONFIGS if not a.warm_start else [
        dict(name="context_warm",environment="contextual",shaping=8,lr=.00012,entropy=.008,warm_start=True),
        dict(name="context_warm_explore",environment="contextual",shaping=8,lr=.00012,entropy=.025,warm_start=True)]
    settings=dict(configs=configs,budget=BUDGET,screen_seeds=SCREEN_SEEDS,deep_seeds=DEEP_SEEDS,
        screen_steps=35000,deep_steps=100000,thresholds=THRESHOLDS,coverage="each action selected by each greedy policy in 500 common held-out episodes; not a training bonus")
    configpath=run/"config.json"
    if configpath.exists() and json.loads(configpath.read_text())!=json.loads(json.dumps(settings)): raise ValueError("Run config mismatch")
    save(configpath,settings)
    if not (run/"counterfactuals.json").exists(): rows=counterfactuals(run)
    else: rows=json.loads((run/"counterfactuals.json").read_text())
    # A reference in the changed simulator, not cross-environment conversion comparison.
    ref=evaluate(contextual_rules,env_factory=SalesEnvContextual,start=SCREEN_START,episodes=500)
    save(run/"rule_screen.json",ref)
    if a.phase=="preflight": return
    spent=0
    screens=[]
    for cfg in configs:
        results=[]
        for seed in SCREEN_SEEDS:
            spent+=35000
            path=run/(cfg["name"]+"_screen")/str(seed)
            model,r=train(cfg,seed,35000,path,SCREEN_START,200)
            pol=policy_for(model)
            m=evaluate(pol,env_factory=SalesEnvContextual,start=SCREEN_START,episodes=500)
            contexts=evaluate_contexts(pol,SCREEN_START+10000)
            save(path/"context_evaluation.json",contexts)
            save(path/"coverage.json",coverage(m))
            save(path/"crm_diagnostics.json",evaluate_crm(model,path))
            results.append(m)
            print("SCREEN",cfg["name"],seed,coverage(m),"conversion",m["conversion_rate"],flush=True)
            visualize(run)
        combined=dict(name=cfg["name"],config=cfg,greedy=summary(results),
                      action_counts=[coverage(m) for m in results],
                      score=float(np.mean([score(m) for m in results])))
        screens.append(combined)
        save(run/"screening.json",screens)
    if a.phase=="screen": return
    # Prioritize consistently learned coverage in screening; final acceptance remains independent.
    selected=max(screens,key=lambda x:(min(sum(n>0 for n in c.values()) for c in x["action_counts"]),x["score"]))
    print("SELECTED",selected["name"],flush=True)
    all_final=[]; context_rows=[]
    for seed in DEEP_SEEDS:
        spent+=100000
        if spent>BUDGET: raise RuntimeError("Budget exceeded")
        cfg=selected["config"]; path=run/(cfg["name"]+"_deep")/str(seed)
        model,_=train(cfg,seed,100000,path,SCREEN_START,200)
        final={}
        for mode in ("greedy","stochastic"):
            pol=policy_for(model,mode=="greedy")
            final[mode]=evaluate(pol,env_factory=SalesEnvContextual,start=FINAL_START,episodes=500,keep_examples=True)
            for row in evaluate_contexts(pol,FINAL_START+10000):
                context_rows.append(dict(seed=seed,mode=mode,**row))
        save(path/"final_evaluation.json",final)
        save(path/"crm_diagnostics.json",evaluate_crm(model,path))
        all_final.append(final)
        save(run/"contexts.json",context_rows)
        print("DEEP",seed,coverage(final["greedy"]),"conversion",final["greedy"]["conversion_rate"],flush=True)
        visualize(run)
    g=summary([r["greedy"] for r in all_final]); st=summary([r["stochastic"] for r in all_final])
    ref=evaluate(contextual_rules,env_factory=SalesEnvContextual,start=FINAL_START,episodes=500)
    covered=all(all(v>0 for v in coverage(r["greedy"]).values()) for r in all_final)
    gates=meets(g,THRESHOLDS) and g["conversion_rate"]["std"]<=10 and g["conversion_rate"]["mean"]>=ref["conversion_rate"]-5
    gates=gates and all(r["greedy"]["unjustified_disqualification_rate"]<=10 for r in all_final)
    save(run/"final_report.json",dict(validated=bool(gates and covered),performance_gates=bool(gates),
         all_actions_each_seed=covered,candidate=selected["name"],greedy=g,stochastic=st,
         action_counts=[coverage(r["greedy"]) for r in all_final],rule_reference=ref,spent=spent,
         note="Synthetic simulator only; action coverage is necessary, not sufficient for contextual utility."))
    print("FINAL validated",bool(gates and covered),flush=True)
    visualize(run)

if __name__=="__main__": main()
