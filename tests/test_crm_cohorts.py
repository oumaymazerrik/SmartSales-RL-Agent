from pathlib import Path
import random
import numpy as np
import pandas as pd
from crm_simulation.generate_diverse import snapshot,stress
from crm_simulation.legacy.generate_crm_prospects import validate_record
from crm_simulation.evaluate_cohorts import rollout,greedy_numpy
from experiments.optimization.sales_env_contextual import SalesEnvContextual
from experiments.optimization.run_contextual import contextual_rules
from deployment.api.contextual import load_contextual

def test_diverse_generator_scenarios():
    rng=random.Random(20261222)
    for name in ("cold","engaged_unqualified","interested","ready_to_buy","hesitant","fatigued","dormant"):
        r=snapshot(rng,name,name)
        s=validate_record(r)
        assert all(0<=v<=1 for v in s.values())
    a=stress(rng,"below","budget_threshold",0)
    b=stress(rng,"exact","budget_threshold",1)
    assert a["available_budget"]<a["product_price"]
    assert b["available_budget"]==b["product_price"]
    assert stress(rng,"expired","expired_cycle",0)["days_remaining"]==0

def test_paired_rollout_contract():
    model,_=load_contextual()
    env=SalesEnvContextual()
    s=np.array([.8,.9,1,.9,.1,.6],np.float32)
    a=rollout(env,greedy_numpy(model),s,5000000)
    b=rollout(env,contextual_rules,s,5000000)
    assert 1<=a["steps"]<=20 and 1<=b["steps"]<=20
    assert a["outcome"]!="ongoing" and b["outcome"]!="ongoing"

def test_cohort_outputs():
    root=Path(__file__).resolve().parents[1]/"crm_simulation"
    count=pd.read_csv(root/"results/cohort_counts.csv")
    assert count.records.sum()==22000 and count.active.sum()==21764
    assert count.expired.sum()==236
    summary=pd.read_csv(root/"results/episode_summary.csv")
    assert summary.episodes.sum()==43528
    assert (summary.unjustified_disqualification_rate==0).all()
    assert set(summary.policy)=={"PPO","Rule-Based"}
