"""Select and export an isolated contextual PPO prototype from validated experiments."""
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from experiments.optimization.train_ppo import ActorCritic,policy_for
from experiments.optimization.test_policies import evaluate
from experiments.optimization.sales_env_contextual import SalesEnvContextual
from experiments.optimization.sales_env_candidate import ACTIONS,FIELDS
from experiments.optimization.run_contextual import contextual_rules

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"experiments/optimization/results/run_contextual_warm_20261220"
MODELS=ROOT/"deployment/models"
OUT=ROOT/"deployment/validation/contextual"
def save(path,data): path.write_text(json.dumps(data,indent=2),encoding="utf-8")
def main():
    torch.set_num_threads(2)
    report=json.loads((RUN/"final_report.json").read_text())
    if not report["validated"] or not report["all_actions_each_seed"]: raise RuntimeError("Run not validated")
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[]
    for directory in sorted((RUN/"context_warm_deep").iterdir()):
        if not directory.is_dir(): continue
        m=json.loads((directory/"final_evaluation.json").read_text())["greedy"]
        d=pd.read_csv(directory/"crm_predictions.csv")
        probs=d[["p_"+x for x in ACTIONS]].to_numpy()
        assert len(d)==5500 and d.lead_id.is_unique and np.isfinite(probs).all()
        assert np.all((probs>=0)&(probs<=1)) and np.allclose(probs.sum(1),1,atol=1e-6)
        assert np.array_equal(np.asarray(ACTIONS)[probs.argmax(1)],d.action.to_numpy())
        active=d[~d.expired]
        ready=(active.readiness>=.8)&(active.interest>=.7)&(active.available_budget>=active.product_price)&(active.fatigue<.5)
        rows.append(dict(seed=int(directory.name),records=len(d),active=len(active),expired=int(d.expired.sum()),
            ready=int(ready.sum()),ready_review=int(active.ready_inappropriate.sum()),
            ready_review_pct=float(100*active.ready_inappropriate.sum()/ready.sum()),
            over_contact=int(active.over_contact_risk.sum()),affordable_disq=int(active.affordable_disqualification.sum()),
            conversion=m["conversion_rate"],churn=m["churn_rate"],timeout=m["timeout_rate"],
            unjustified_disq=m["unjustified_disqualification_rate"],cost=m["mean_cost"],
            all_actions=all(m["action_counts"][a]>0 for a in ACTIONS)))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"checkpoint_comparison.csv",index=False)
    qualified=df[(df.over_contact==0)&(df.affordable_disq==0)&(df.all_actions)&(df.conversion>=25)&(df.churn<=15)&(df.timeout<=45)&(df.unjustified_disq<=5)]
    if qualified.empty: raise RuntimeError("No checkpoint eligible")
    # CRM-oriented selection: minimize readiness review flags; tie-break on conversion, then cost.
    selected=qualified.sort_values(["ready_review","conversion","cost","seed"],ascending=[True,False,True,True]).iloc[0]
    seed=int(selected.seed)
    directory=RUN/"context_warm_deep"/str(seed)
    checkpoint=torch.load(directory/"latest.pt",map_location="cpu",weights_only=False)
    assert checkpoint["total"]==checkpoint["steps"]==100000 and checkpoint["seed"]==seed
    cfg=checkpoint["cfg"]
    assert cfg["environment"]=="contextual" and cfg["warm_start"]
    model=ActorCritic(cfg.get("width",64))
    model.load_state_dict(checkpoint["model"],strict=True); model.eval()
    # Separate seeds from screening/selection; same environment and states for rule baseline.
    heldout=3700000
    final=evaluate(policy_for(model),env_factory=SalesEnvContextual,start=heldout,episodes=1000)
    baseline=evaluate(contextual_rules,env_factory=SalesEnvContextual,start=heldout,episodes=1000)
    gates=(final["conversion_rate"]>=25 and final["conversion_rate"]>=baseline["conversion_rate"]-5
           and final["churn_rate"]<=15 and final["timeout_rate"]<=45
           and final["unjustified_disqualification_rate"]<=5 and all(n>0 for n in final["action_counts"].values()))
    save(OUT/"independent_simulation.json",dict(seed=seed,start=heldout,episodes=1000,passed=bool(gates),ppo=final,rule=baseline))
    if not gates: raise RuntimeError("Fresh evaluation failed; no export")
    d=pd.read_csv(directory/"crm_predictions.csv")
    active=d[~d.expired].copy()
    # Verify checkpoint inference against saved CRM probabilities.
    with torch.inference_mode():
        prob=model(torch.tensor(d[list(FIELDS)].to_numpy(),dtype=torch.float32))[0].softmax(-1).numpy()
    assert np.allclose(prob,d[["p_"+a for a in ACTIONS]].to_numpy(),atol=1e-6)
    scenario=pd.crosstab(active.scenario_type,active.action).reindex(columns=ACTIONS,fill_value=0)
    scenario.to_csv(OUT/"active_crm_scenarios.csv")
    # Flag only, do not silently replace PPO recommendations.
    d["review_reason"]=np.select([d.expired,d.over_contact_risk,d.affordable_disqualification,d.ready_inappropriate],
        ["expired_cycle","high_fatigue_contact","budget_sufficient_disqualification","ready_lead_review"],default="")
    d[d.review_reason!=""].to_csv(OUT/"crm_review_queue.csv",index=False)
    save(OUT/"crm_audit.json",dict(selected_seed=seed,records=len(d),active=len(active),expired=int(d.expired.sum()),
        ready=int(selected.ready),ready_review=int(selected.ready_review),ready_review_pct=float(selected.ready_review_pct),
        active_action_counts={k:int(v) for k,v in active.action.value_counts().items()},
        active_unaffordable=int((active.available_budget<active.product_price).sum()),
        active_unaffordable_disqualified=int(((active.available_budget<active.product_price)&(active.action=="Disqualify")).sum()),
        synthetic_only=True))
    model_path=MODELS/"ppo_contextual_v4.pth"
    meta_path=MODELS/"contextual_model_metadata.json"
    torch.save(model.state_dict(),model_path)
    sha=hashlib.sha256(model_path.read_bytes()).hexdigest()
    meta=dict(model_name="SmartSales contextual PPO",model_version="4.0-contextual",algorithm="PPO-Clip",
        initialization="behavior cloning warm start; PPO-only optimization afterwards",training_seed=seed,
        training_steps=100000,inference_mode="greedy",deployment_status="prototype",
        validation_domain="synthetic simulation and synthetic CRM snapshots",framework="PyTorch",
        torch_version=str(torch.__version__),state_dimension=6,action_dimension=5,state_features=list(FIELDS),
        action_mapping={str(i):a for i,a in enumerate(ACTIONS)},width=cfg.get("width",64),activation="Tanh",
        model_file=model_path.name,sha256=sha,exported_at=datetime.now(timezone.utc).isoformat(),
        source_checkpoint=str((directory/"latest.pt").relative_to(ROOT)),
        selection="Zero active over-contact/affordable-disqualification flags; all actions covered; performance gates; fewest ready-lead review flags, then conversion and cost.",
        fresh_simulation={"seed_start":heldout,"episodes":1000,"ppo":final,"rule":baseline},
        limitations=["Synthetic dynamics and CRM snapshots only","Policy probabilities are not conversion probabilities",
        "Critic value estimates shaped discounted returns in simulator units","Human approval required; no automatic Salesforce write"])
    save(meta_path,meta)
    print("Selected",seed,"fresh simulation",final["conversion_rate"],"rule",baseline["conversion_rate"],"CRM review",int(selected.ready_review),"/",int(selected.ready))
    print("EXPORTED",model_path)
if __name__=="__main__": main()
