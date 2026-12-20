"""Bounded multi-stage experiment driver. Run as module from repository root."""
import argparse, json, sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from gymnasium.utils.env_checker import check_env
from .sales_env_candidate import SalesEnvCandidate, PROFILES
from .test_policies import baseline_suite, evaluate, rules
from .train_ppo import train,policy_for
from .evaluate_models import evaluate_crm
from .visualize_results import visualize

ROOT=Path(__file__).resolve().parent

def save(path,data):
    path.write_text(json.dumps(data,indent=2),encoding="utf-8")

def summary(results):
    keys=["conversion_rate","churn_rate","timeout_rate","unjustified_disqualification_rate","mean_cost","mean_steps","repeated_rate","mean_reward"]
    return {k:{"mean":float(np.mean([r[k] for r in results])),"std":float(np.std([r[k] for r in results],ddof=1)) if len(results)>1 else None} for k in keys}

def meets(m,t):
    return m["conversion_rate"]["mean"]>=t["conversion_rate"] and all(m[k]["mean"]<=t[k] for k in t if k!="conversion_rate")

def score(m):
    # External business utility proxy, same evaluation dynamics for all candidates.
    return m["conversion_rate"]-m["churn_rate"]-.5*m["timeout_rate"]-2*m["unjustified_disqualification_rate"]-.4*m["mean_cost"]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",type=Path,default=ROOT/"configs/default.json")
    p.add_argument("--run",type=Path); p.add_argument("--phase",choices=["smoke","screen","full"],default="full")
    p.add_argument("--threads",type=int,default=2); p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    args=p.parse_args()
    cfg=json.loads(args.config.read_text(encoding="utf-8-sig"))
    run=args.run or ROOT/"results"/datetime.now().strftime("%Y%m%d_%H%M%S")
    run.mkdir(parents=True,exist_ok=True)
    snapshot=run/"config.json"
    if snapshot.exists() and json.loads(snapshot.read_text())!=cfg: raise ValueError("Run config differs")
    save(snapshot,cfg)
    torch.set_num_threads(max(1,min(args.threads,4)))
    device=("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
    print("RUN",run,"device",device,flush=True)
    check_env(SalesEnvCandidate(),skip_render_check=True)
    basepath=run/"baseline.json"
    if not basepath.exists():
        base=baseline_suite(episodes=60)
        save(basepath,base)
    else: base=json.loads(basepath.read_text())
    pd.json_normalize(base).drop(columns=["examples"],errors="ignore").to_csv(run/"baseline.csv",index=False)
    # Explicit feasibility checks, not tuned on PPO results.
    lookup={(r["policy"],r["profile"]):r for r in base}
    if lookup["rules","ready"]["conversion_rate"]<20 or lookup["repeat_email","ready"]["conversion_rate"]!=0 or lookup["rules","no_budget"]["qualified_disqualification_rate"]!=100:
        raise RuntimeError("Candidate fails business feasibility checks")
    print("BASELINE rules/mixed",lookup["rules","mixed"]["conversion_rate"],"ready",lookup["rules","ready"]["conversion_rate"],flush=True)
    # Legacy trajectories on matched named profiles (mixed resets retain version-specific distributions).
    legacy_path=run/"legacy_baselines.json"
    if not legacy_path.exists():
        from experiments.v3_1.sales_env_v31 import SalesEnvV31
        from experiments.v3_2.sales_env_v32 import SalesEnvV32
        from experiments.v3_3.sales_env_v33 import SalesEnvV33
        legacy={}
        for klass in (SalesEnvV31,SalesEnvV32,SalesEnvV33):
            legacy[klass.__name__]=baseline_suite(klass,episodes=30,legacy=True)
            save(legacy_path,legacy)
    candidates=cfg["candidates"][:cfg["max_candidates"]]
    spent=0; screens=[]; failures=[]
    def execute(c,phase,seed,steps,eval_start):
        nonlocal spent
        if spent+steps>cfg["max_training_steps"]: raise RuntimeError("Training budget exhausted")
        spent+=steps
        path=run/(c["name"]+"_"+phase)/str(seed)
        model,result=train(c,seed,steps,path,eval_start,cfg["eval_episodes"],device)
        crm=evaluate_crm(model,path); save(path/"crm_diagnostics.json",crm)
        return model,result
    for c in candidates:
        try:
            execute(c,"smoke",cfg["screen_seeds"][0],cfg["smoke_steps"],cfg["screen_eval_start"])
            visualize(run)
            if args.phase=="smoke": continue
            results=[]
            for seed in cfg["screen_seeds"]:
                _,r=execute(c,"screen",seed,cfg["screen_steps"],cfg["screen_eval_start"])
                results.append(r)
                visualize(run)
            m=summary([r["greedy"] for r in results])
            screens.append(dict(name=c["name"],config=c,greedy=m,stochastic=summary([r["stochastic"] for r in results]),score=float(np.mean([score(r["greedy"]) for r in results]))))
            save(run/"screening.json",screens)
        except Exception as exc:
            failures.append(dict(candidate=c["name"],error=repr(exc)))
            save(run/"failures.json",failures)
            print("FAILURE",c["name"],repr(exc),flush=True)
    if args.phase!="full":
        save(run/"status.json",dict(phase=args.phase,spent=spent,validated=False,failures=failures))
        visualize(run); return
    # Only deepen one candidate, selected by two independent training seeds.
    # Screening gates are deliberately looser than final validation.
    eligible=[s for s in screens if s["greedy"]["conversion_rate"]["mean"]>=5 and s["greedy"]["unjustified_disqualification_rate"]["mean"]<=25 and s["greedy"]["churn_rate"]["mean"]<=40]
    if not eligible:
        save(run/"final_report.json",dict(validated=False,reason="No candidate passed screening gates",spent=spent,failures=failures))
        visualize(run); return
    selected=max(eligible,key=lambda s:s["score"]); c=selected["config"]
    deep=[]; robustness=[]
    # Final seeds are excluded from evaluation during optimization: use screening seeds for periodic checks.
    for seed in cfg["deep_seeds"]:
        model,_=execute(c,"deep",seed,cfg["deep_steps"],cfg["screen_eval_start"])
        path=run/(c["name"]+"_deep")/str(seed)
        results={}
        for mode in ("greedy","stochastic"):
            pol=policy_for(model,mode=="greedy")
            results[mode]=evaluate(pol,start=cfg["final_eval_start"],episodes=cfg["eval_episodes"],keep_examples=True)
            for profile,state in PROFILES.items():
                for sensitivity in (.85,1.,1.15):
                    res=evaluate(pol,start=cfg["final_eval_start"]+10000,episodes=80,profile=state,
                                 env_factory=lambda s=sensitivity:SalesEnvCandidate(sensitivity=s))
                    robustness.append(dict(seed=seed,mode=mode,profile=profile,sensitivity=sensitivity,dataset="synthetic",**res))
        deep.append(results); save(path/"final_evaluation.json",results)
        save(run/"robustness.json",robustness); visualize(run)
    g=summary([r["greedy"] for r in deep]); st=summary([r["stochastic"] for r in deep])
    reference=evaluate(lambda s,t,rng:rules(s),start=cfg["final_eval_start"],episodes=cfg["eval_episodes"])
    # Predeclared final gates: absolute targets, stable seeds, no substantial loss versus rule policy.
    accepted=meets(g,cfg["thresholds"]) and g["conversion_rate"]["std"]<=10 and g["conversion_rate"]["mean"]>=reference["conversion_rate"]-5
    accepted=accepted and all(r["greedy"]["unjustified_disqualification_rate"]<=10 for r in deep)
    save(run/"final_report.json",dict(validated=bool(accepted),candidate=c["name"],greedy=g,stochastic=st,rule_reference=reference,criteria=cfg["thresholds"],spent=spent,failures=failures,reason="All aggregate gates passed" if accepted else "Final gates not met; no model selected"))
    visualize(run)
    print("FINAL validated",accepted,flush=True)

if __name__=="__main__": main()
