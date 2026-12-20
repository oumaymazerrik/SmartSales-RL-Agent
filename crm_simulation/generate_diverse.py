"""Diversified, synthetic CRM evaluation cohort. Does not overwrite v1.2 or train PPO."""
import argparse,json,random
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from deployment.api.state_builder import CRMProspect,StateBuilder
from deployment.api.contextual import load_contextual
from crm_simulation.legacy.generate_crm_prospects import validate_record
from crm_simulation.legacy import generate_crm_activities as activities

from experiments.optimization.sales_env_candidate import ACTIONS,FIELDS


ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"crm_simulation/outputs_diverse_v2"
SEED=20261221
# Independent scenario design, not fitted on predictions.
# Counts total 5,000 standard records. Each tuple: count, engagement style,
# interest range, readiness range, weekly contacts range.
SEGMENTS={
    "cold": (900,"low",(5,40),(5,35),(0,2)),
    "engaged_unqualified": (900,"high",(30,65),(15,50),(1,4)),
    "interested": (850,"medium",(60,90),(40,75),(1,4)),
    "ready_to_buy": (650,"high",(75,100),(80,100),(0,3)),
    "hesitant": (650,"medium",(45,80),(25,60),(0,4)),
    "fatigued": (550,"high",(55,95),(40,90),(5,9)),
    "dormant": (500,"low",(5,50),(5,45),(0,1)),
}
STRESS=("insufficient_budget","budget_threshold","urgent_deadline","expired_cycle",
        "ready_to_buy","highly_interested","over_contacted","promising_but_fatigued",
        "silent_prospect","contradictory_signals")
BUDGET_CATEGORIES=("insufficient","near_short","sufficient","surplus")
BUDGET_WEIGHTS=(.20,.15,.40,.25)
BUDGET_RANGES=((.05,.70),(.70,.99),(1.,1.2),(1.2,2.0))

def snapshot(rng,lead_id,segment):
    _,style,ir,rr,cr=SEGMENTS[segment]
    price=rng.choice([2000,5000,10000,15000,25000,30000])
    cycle=rng.choice([30,60,90,120])
    if style=="low":
        opened=rng.randint(0,2); replied=rng.randint(0,min(1,opened)); calls=rng.randint(0,1)
    elif style=="medium":
        opened=rng.randint(2,6); replied=rng.randint(0,min(3,opened)); calls=rng.randint(1,3)
    else:
        opened=rng.randint(4,9); replied=rng.randint(2,min(5,opened)); calls=rng.randint(2,5)
    contacts=rng.randint(*cr)
    age=rng.randint(7,30) if contacts==0 else (rng.randint(0,1) if segment=="fatigued" else rng.randint(0,6))
    budget_category=rng.choices(BUDGET_CATEGORIES,weights=BUDGET_WEIGHTS,k=1)[0]
    ratio=rng.uniform(*BUDGET_RANGES[BUDGET_CATEGORIES.index(budget_category)])
    # Vary time independently, but keep standard cycles active.
    remaining=rng.randint(max(1,int(.15*cycle)),cycle)
    if segment=="dormant": remaining=rng.randint(1,max(1,cycle//2))
    record=dict(lead_id=lead_id,emails_opened=opened,emails_replied=replied,calls_answered=calls,
        interest_score=round(rng.uniform(*ir),2),available_budget=round(price*ratio,2),product_price=float(price),
        readiness_score=round(rng.uniform(*rr),2),contacts_last_7_days=contacts,days_since_last_contact=age,
        days_remaining=remaining,sales_cycle_days=cycle)
    return record

def stress(rng,lead_id,scenario,k):
    base="ready_to_buy" if scenario in ("ready_to_buy","budget_threshold","urgent_deadline","expired_cycle") else "interested"
    d=snapshot(rng,lead_id,base); price=d["product_price"]
    # Isolate the intended challenge when useful; no outcome label is supplied.
    if scenario=="insufficient_budget":
        d.update(available_budget=round(price*rng.uniform(.02,.60),2),interest_score=95,readiness_score=88)
    elif scenario=="budget_threshold":
        d.update(available_budget=round(price*(.999 if k%2==0 else 1.),2),interest_score=90,readiness_score=85,
                 contacts_last_7_days=1,days_since_last_contact=3)
    elif scenario=="urgent_deadline":
        d.update(days_remaining=rng.randint(1,3),available_budget=price*1.2)
    elif scenario=="expired_cycle":
        d.update(days_remaining=0,available_budget=price*1.2)
    elif scenario=="ready_to_buy":
        d.update(available_budget=price*rng.uniform(1.05,1.7),interest_score=rng.uniform(90,100),readiness_score=rng.uniform(90,100),
                 contacts_last_7_days=1,days_since_last_contact=3)
    elif scenario=="highly_interested":
        d.update(available_budget=price*1.2,interest_score=rng.uniform(90,100),readiness_score=rng.uniform(40,65))
    elif scenario=="over_contacted":
        d.update(contacts_last_7_days=rng.randint(7,10),days_since_last_contact=0,available_budget=price*1.2)
    elif scenario=="promising_but_fatigued":
        d.update(contacts_last_7_days=7,days_since_last_contact=0,available_budget=price*1.2,
                 interest_score=95,readiness_score=85)
    elif scenario=="silent_prospect":
        d.update(emails_opened=0,emails_replied=0,calls_answered=0,contacts_last_7_days=0,
                 days_since_last_contact=rng.randint(15,60),available_budget=price*1.2)
    elif scenario=="contradictory_signals":
        if k%2==0:
            d.update(emails_opened=0,emails_replied=0,calls_answered=0,interest_score=95,readiness_score=90)
        else:
            d.update(emails_opened=8,emails_replied=4,calls_answered=5,interest_score=10,readiness_score=10)
        d.update(available_budget=price*1.2)
    else: raise ValueError(scenario)
    d["available_budget"]=round(d["available_budget"],2)
    d["interest_score"]=round(d["interest_score"],2); d["readiness_score"]=round(d["readiness_score"],2)
    return d

def generate(seed=SEED,multiplier=1,special_per_type=50,prefix="DIV"):
    rng=random.Random(seed)
    rows=[]
    for segment,(count,*_) in SEGMENTS.items():
        for _ in range(count*multiplier):
            d=snapshot(rng,f"{prefix}-LEAD-{len(rows)+1:05d}",segment)
            rows.append(dict(dataset="standard",scenario_type=segment,**d))
    for scenario in STRESS:
        for k in range(special_per_type):
            d=stress(rng,f"{prefix}-CASE-{len(rows)-5000*multiplier+1:05d}",scenario,k)
            rows.append(dict(dataset="special",scenario_type=scenario,**d))
    # Metadata remains outside the Pydantic CRM contract.
    states=[]
    for row in rows:
        normalized=validate_record(row)
        ratio=row["available_budget"]/row["product_price"]
        states.append(dict(lead_id=row["lead_id"],dataset=row["dataset"],scenario_type=row["scenario_type"],
                           budget_ratio=ratio,**normalized))
    df=pd.DataFrame(rows); s=pd.DataFrame(states)
    assert len(df)==5000*multiplier+len(STRESS)*special_per_type and df.lead_id.is_unique and len(s)==len(df) and s.lead_id.is_unique
    assert np.isfinite(s[list(FIELDS)].to_numpy()).all()
    assert s[list(FIELDS)].ge(0).all().all() and s[list(FIELDS)].le(1).all().all()
    return df,s

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=OUT)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--multiplier",type=int,default=1)
    p.add_argument("--special-per-type",type=int,default=50)
    p.add_argument("--prefix",default="DIV")
    args=p.parse_args()
    if args.multiplier<1 or args.special_per_type<1: p.error("Positive sample sizes required")
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    df,s=generate(args.seed,args.multiplier,args.special_per_type,args.prefix)
    n_standard=5000*args.multiplier
    n_special=len(STRESS)*args.special_per_type
    df[df.dataset=="standard"].to_csv(out/f"crm_prospects_{n_standard}.csv",index=False)
    df[df.dataset=="special"].to_csv(out/f"crm_special_scenarios_{n_special}.csv",index=False)
    s.to_csv(out/"crm_initial_states.csv",index=False)
    # History is illustrative; only recency/count, not all aggregate counters, is reconstructed.
    activities.RNG.seed(args.seed+1)
    events=activities.generate(df.to_dict("records"))
    activities.validate(df.to_dict("records"),events)
    pd.DataFrame(events).to_csv(out/"crm_activities.csv",index=False)
    torch.set_num_threads(2)
    model,meta=load_contextual()
    with torch.inference_mode():
        probs=model(torch.tensor(s[list(FIELDS)].to_numpy(),dtype=torch.float32))[0].softmax(-1).numpy()
    pred=s.merge(df[["lead_id","available_budget","product_price","days_remaining"]],on="lead_id",validate="one_to_one")
    for i,a in enumerate(ACTIONS): pred["p_"+a]=probs[:,i]
    pred["action"]=np.asarray(ACTIONS)[probs.argmax(1)]
    pred["expired"]=pred.days_remaining==0
    pred["over_contact_risk"]=(pred.fatigue>=.7)&pred.action.isin(ACTIONS[:3])
    pred["affordable_disqualification"]=(pred.budget_ratio>=1)&(pred.action=="Disqualify")
    ready=(pred.readiness>=.8)&(pred.interest>=.7)&(pred.budget_ratio>=1)&(pred.fatigue<.5)&~pred.expired
    pred["ready_review"]=ready&pred.action.isin(["Email","Wait","Disqualify"])
    pred["review_only"]=pred[["expired","over_contact_risk","affordable_disqualification","ready_review"]].any(axis=1)
    pred.to_csv(out/"ppo_crm_predictions.csv",index=False)
    active=pred[~pred.expired].copy()
    pd.crosstab([active.dataset,active.scenario_type],active.action).reindex(columns=ACTIONS,fill_value=0).to_csv(out/"ppo_scenario_summary.csv")
    pd.crosstab([pred.dataset,pred.scenario_type],pred.action).reindex(columns=ACTIONS,fill_value=0).to_csv(out/"ppo_scenario_summary_all.csv")
    old=json.loads((ROOT/"deployment/validation/contextual/crm_audit.json").read_text())
    audit=dict(seed=args.seed,model_version=meta["model_version"],model_seed=meta["training_seed"],standard=n_standard,special=n_special,records=len(pred),
        active=len(active),expired=int(pred.expired.sum()),activities=len(events),
        budget_mix_standard_assumption=dict(zip(BUDGET_CATEGORIES,BUDGET_WEIGHTS)),
        standard_segments={k:v[0]*args.multiplier for k,v in SEGMENTS.items()},special_counts=dict(Counter(df.loc[df.dataset=="special","scenario_type"])),
        affordable=int((active.budget_ratio>=1).sum()),unaffordable=int((active.budget_ratio<1).sum()),
        actions_all={a:int((pred.action==a).sum()) for a in ACTIONS},
        actions_active={a:int((active.action==a).sum()) for a in ACTIONS},
        active_over_contact=int(active.over_contact_risk.sum()),active_affordable_disqualification=int(active.affordable_disqualification.sum()),
        ready_count=int(ready.sum()),ready_review=int(active.ready_review.sum()),review_only=int(pred.review_only.sum()),
        previous_active=old["active"],previous_unaffordable=old["active_unaffordable"],
        previous_actions_active=old["active_action_counts"],
        limitation="Synthetic stress cohort; illustrative segment and budget shares, not calibrated real prevalence. One-step action recommendations, not conversion outcomes. No training or model modification.")
    (out/"simulation_report.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(json.dumps(audit,indent=2))
if __name__=="__main__": main()
