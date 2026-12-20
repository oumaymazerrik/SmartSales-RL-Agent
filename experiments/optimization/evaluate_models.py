"""CRM snapshot diagnostics, not observed conversions."""
from pathlib import Path
import numpy as np
import pandas as pd
from .sales_env_candidate import ACTIONS,FIELDS

def evaluate_crm(model,path):
    from .train_ppo import torch
    root=Path(__file__).resolve().parents[2]/"crm_simulation"/"outputs"
    states=pd.read_csv(root/"crm_initial_states.csv")
    raw=pd.concat([pd.read_csv(root/"crm_prospects_5000.csv"),pd.read_csv(root/"crm_special_scenarios_500.csv")],ignore_index=True)
    activities=pd.read_csv(root/"crm_activities.csv")
    counts=activities.groupby("lead_id").size().rename("synthetic_activity_count")
    df=states.merge(raw[["lead_id","available_budget","product_price","contacts_last_7_days","days_remaining"]],on="lead_id",validate="one_to_one").join(counts,on="lead_id")
    assert len(df)==5500 and df.lead_id.is_unique and len(activities)==33215
    x=torch.tensor(df[list(FIELDS)].to_numpy(),dtype=torch.float32,device=next(model.parameters()).device)
    with torch.no_grad(): p=model(x)[0].softmax(-1).cpu().numpy()
    for a,name in enumerate(ACTIONS): df["p_"+name]=p[:,a]
    df["action"]=np.array(ACTIONS)[p.argmax(1)]
    df["expired"]=df.days_remaining<=0
    df["over_contact_risk"]=(df.fatigue>=.7)&df.action.isin(ACTIONS[:3])
    df["affordable_disqualification"]=(df.available_budget>=df.product_price)&(df.action=="Disqualify")
    df["ready_inappropriate"]=(df.readiness>=.8)&(df.interest>=.7)&(df.available_budget>=df.product_price)&(df.fatigue<.5)&df.action.isin(["Email","Wait","Disqualify"])&~df.expired
    df.to_csv(path/"crm_predictions.csv",index=False)
    pd.crosstab(df.scenario_type,df.action).reindex(columns=ACTIONS,fill_value=0).to_csv(path/"crm_scenarios.csv")
    return {k:int(df[k].sum()) for k in ["expired","over_contact_risk","affordable_disqualification","ready_inappropriate"]}|{"records":len(df),"synthetic_activities":len(activities)}
