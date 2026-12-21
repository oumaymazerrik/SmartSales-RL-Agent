"""Controlled DQN/DDQN/VPG/PPO study on the contextual V4 simulator.

All four agents are freshly initialized, use the same interaction budget,
training reward shaping and held-out CRM initial states. The exported PPO is
reported separately because it has a different warm-start/selection history.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from deployment.api.contextual import load_contextual
from deployment.api.state_builder import CRMProspect, StateBuilder
from deployment.salesforce.adapter import to_crm_payload
from deployment.salesforce.prepare_recommendations import load_mapping
from deployment.salesforce.simulate_sales_cycles import read_local, read_live, seed_for, simulate_episode, summarize, SIM_ID
from experiments.optimization.sales_env_candidate import FIELDS, ACTIONS
from experiments.optimization.sales_env_contextual import SalesEnvContextual
from experiments.optimization.train_ppo import ActorCritic, gae
from experiments.optimization.run_contextual import contextual_rules
from crm_simulation.evaluate_cohorts import greedy_numpy

ROOT = Path(__file__).resolve().parents[2]
ALGORITHMS = ('DQN','DDQN','VPG','PPO')
GAMMA, SHAPING = .99, 8.


def q_network():
    return nn.Sequential(nn.Linear(6,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,5))


def q_targets(online_next,target_next,rewards,terminal,double,gamma=GAMMA):
    if double:
        best = online_next.argmax(dim=1,keepdim=True)
        future = target_next.gather(1,best).squeeze(1)
    else:
        future = target_next.max(dim=1).values
    return rewards + gamma*(1-terminal)*future


def numpy_network(model):
    layers = [(m.weight.detach().cpu().numpy().copy(),m.bias.detach().cpu().numpy().copy()) for m in model if isinstance(m,nn.Linear)]
    def predict(s):
        for i,(w,b) in enumerate(layers):
            s=w@s+b
            if i<len(layers)-1: s=np.tanh(s)
        return s
    return predict


def train_q(algorithm,seed,steps):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    online,target=q_network(),q_network()
    target.load_state_dict(online.state_dict()); target.requires_grad_(False)
    optimizer=torch.optim.Adam(online.parameters(),lr=.0003)
    env=SalesEnvContextual(shaping=SHAPING,gamma=GAMMA)
    obs,_=env.reset(seed=seed)
    capacity=min(50000,steps+1)
    xs=np.empty((capacity,6),np.float32); ns=np.empty_like(xs)
    aa=np.empty(capacity,np.int64); rr=np.empty(capacity,np.float32); dd=np.empty(capacity,np.float32)
    predict=numpy_network(online)
    for step in range(steps):
        eps=max(.05,1-.95*step/max(1,steps*.8))
        action=int(rng.integers(5)) if rng.random()<eps else int(predict(obs).argmax())
        nxt,reward,term,trunc,_=env.step(action)
        i=step%capacity; xs[i]=obs; ns[i]=nxt; aa[i]=action; rr[i]=reward; dd[i]=float(term or trunc)
        obs=env.reset()[0] if term or trunc else nxt
        if step>=511 and step%4==0:
            ids=rng.integers(min(step+1,capacity),size=64)
            x=torch.from_numpy(xs[ids]); n=torch.from_numpy(ns[ids]); a=torch.from_numpy(aa[ids]);
            with torch.no_grad(): y=q_targets(online(n),target(n),torch.from_numpy(rr[ids]),torch.from_numpy(dd[ids]),algorithm=='DDQN')
            loss=nn.functional.smooth_l1_loss(online(x).gather(1,a[:,None]).squeeze(1),y)
            optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(online.parameters(),5); optimizer.step()
            predict=numpy_network(online)
        if (step+1)%1000==0: target.load_state_dict(online.state_dict())
    env.close()
    return online


def train_actor(algorithm,seed,steps):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=ActorCritic(64); optimizer=torch.optim.Adam(model.parameters(),lr=.0003,eps=1e-5)
    env=SalesEnvContextual(shaping=SHAPING,gamma=GAMMA)
    obs,_=env.reset(seed=seed); total=0
    while total<steps:
        actor=numpy_network(model.actor)
        states=[]; next_states=[]; acts=[]; rewards=[]; dones=[]; old_logps=[]
        # Freeze the behavior policy throughout each on-policy rollout.
        for _ in range(min(512,steps-total)):
            logits=actor(obs); p=np.exp(logits.astype(np.float64)-logits.max()); p/=p.sum()
            action=int(rng.choice(5,p=p)); nxt,reward,term,trunc,_=env.step(action)
            states.append(obs.copy()); next_states.append(nxt.copy()); acts.append(action); rewards.append(reward)
            dones.append(term or trunc); old_logps.append(np.log(max(p[action],1e-12)))
            obs=env.reset()[0] if term or trunc else nxt
            total+=1
        x=torch.tensor(np.array(states),dtype=torch.float32); a=torch.tensor(acts,dtype=torch.long)
        with torch.no_grad():
            v=model.critic(x).squeeze(-1).numpy()
            nv=model.critic(torch.tensor(np.array(next_states),dtype=torch.float32)).squeeze(-1).numpy()
        if algorithm=='PPO':
            adv,returns=gae(rewards,v,nv,dones,dones,GAMMA,.95)
        else:
            # VPG: Monte Carlo reward-to-go, with critic bootstrap only at a rollout boundary.
            carry=0. if dones[-1] else nv[-1]
            returns=np.zeros(len(rewards),np.float32)
            for j in reversed(range(len(rewards))):
                carry=rewards[j]+GAMMA*carry*(not dones[j]); returns[j]=carry
            adv=returns-v
        adv=torch.tensor(adv,dtype=torch.float32); adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
        ret=torch.tensor(returns,dtype=torch.float32); old=torch.tensor(old_logps,dtype=torch.float32)
        for _ in range(4 if algorithm=='PPO' else 1):
            batches=torch.randperm(len(x)).split(128) if algorithm=='PPO' else [torch.arange(len(x))]
            for ids in batches:
                logits,value=model(x[ids]); dist=Categorical(logits=logits); logp=dist.log_prob(a[ids])
                if algorithm=='PPO':
                    ratio=(logp-old[ids]).exp(); pg=-torch.minimum(ratio*adv[ids],ratio.clamp(.8,1.2)*adv[ids]).mean()
                else: pg=-(logp*adv[ids]).mean()
                loss=pg+.5*(value-ret[ids]).square().mean()-.01*dist.entropy().mean()
                optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),.5); optimizer.step()
    env.close()
    return model


def train(algorithm,seed,steps):
    return train_q(algorithm,seed,steps) if algorithm in ('DQN','DDQN') else train_actor(algorithm,seed,steps)


def evaluate_policy(policy,cohort):
    env=SalesEnvContextual()
    rows=[]
    try:
        for identifier,initial in cohort:
            result,_=simulate_episode(env,policy,initial,seed_for(identifier))
            rows.append(result)
    finally: env.close()
    # Same metric implementation as the Salesforce simulator.
    stats=summarize([{'ppo':row,'rule':row} for row in rows])['ppo']
    stats['mean_reward']=round(float(np.mean([r['reward'] for r in rows])),4)
    stats['mean_cost']=round(float(np.mean([r['cost'] for r in rows])),4)
    stats['mean_steps']=round(float(np.mean([r['steps'] for r in rows])),4)
    return stats


def aggregate(rows):
    out=[]
    for algorithm in ALGORITHMS:
        subset=[r for r in rows if r['algorithm']==algorithm]
        rates=[r['metrics']['conversion_rate_all'] for r in subset]
        coverage=[sum(r['metrics']['simulated_actions'][a]>0 for a in ACTIONS) for r in subset]
        out.append({'algorithm':algorithm,'seed_count':len(subset),'conversion_mean':round(float(np.mean(rates)),4),
                    'conversion_std':round(float(np.std(rates,ddof=1)),4) if len(rates)>1 else None,
                    'conversion_active_mean':round(float(np.mean([r['metrics']['conversion_rate_active'] for r in subset])),4),
                    'reward_mean':round(float(np.mean([r['metrics']['mean_reward'] for r in subset])),4),
                    'cost_mean':round(float(np.mean([r['metrics']['mean_cost'] for r in subset])),4),
                    'churn_mean':round(float(np.mean([100*r['metrics']['outcomes']['churn']/r['metrics']['prospects'] for r in subset])),4),
                    'unjustified_mean':round(float(np.mean([100*r['metrics']['outcomes']['unjustified_disqualification']/r['metrics']['prospects'] for r in subset])),4),
                    'coverage_min':min(coverage),'all_actions_seeds':sum(c==5 for c in coverage),
                    'action_counts_mean':{a:round(float(np.mean([r['metrics']['simulated_actions'][a] for r in subset])),2) for a in ACTIONS}})
    return out


def publish_dashboard(report):
    data={k:v for k,v in report.items() if k!='runs'}
    target=ROOT/'deployment/salesforce/force-app/main/default/lwc/smartSalesDashboard/benchmarkData.js'
    target.write_text('/* Generated by compare_v4.py; do not edit. */\nexport const BENCHMARK = '+json.dumps(data,ensure_ascii=False,indent=2)+';\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,default=30000)
    parser.add_argument('--seeds',type=int,nargs='+',default=[71,72,73])
    parser.add_argument('--org'); parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--publish-dashboard',action='store_true')
    args=parser.parse_args()
    if args.steps<512 or len(set(args.seeds))!=len(args.seeds): parser.error('Require >=512 steps and unique seeds')
    torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=False)
    mapping=load_mapping(); records=read_live(args.org,mapping) if args.org else read_local()
    if len(records)!=1500 or len({r[SIM_ID] for r in records})!=1500: parser.error('Expected 1500 unique synthetic Leads')
    from deployment.salesforce.fictitious_profiles import SIMULATION_ID
    if any(not SIMULATION_ID.fullmatch(str(r[SIM_ID])) or not str(r.get('Description','')).startswith('SYNTHETIC TEST DATA ONLY | ') for r in records): parser.error('Non-synthetic Lead found')
    cohort=[]
    for r in records:
        state=StateBuilder.build(CRMProspect.model_validate(to_crm_payload(r,mapping)))
        cohort.append((r[SIM_ID],np.array([state[k] for k in FIELDS],np.float32)))
    rows=[]
    for seed in args.seeds:
        for algorithm in ALGORITHMS:
            start=time.perf_counter(); print('TRAIN',algorithm,seed,args.steps,flush=True)
            model=train(algorithm,seed,args.steps)
            torch.save(model.state_dict(),args.output/f'{algorithm.lower()}_{seed}.pth')
            policy=greedy_numpy(model) if algorithm in ('VPG','PPO') else lambda s,t,rng,p=numpy_network(model): int(p(s).argmax())
            metrics=evaluate_policy(policy,cohort)
            rows.append({'algorithm':algorithm,'seed':seed,'training_steps':args.steps,'metrics':metrics,'elapsed_seconds':round(time.perf_counter()-start,2)})
            (args.output/'runs.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
            print('RESULT',algorithm,seed,metrics['conversion_rate_all'],flush=True)
    deployed,meta=load_contextual()
    report={'environment':'V4-contextual','source':'Salesforce synthetic Leads' if args.org else 'local 1500-profile Salesforce demo cohort',
            'prospects':len(cohort),'seeds':args.seeds,'steps_per_agent_seed':args.steps,'initialization':'fresh random initialization',
            'training_reward_shaping':SHAPING,'evaluation_reward_shaping':0,'inference':'greedy','runs':rows,
            'comparison':aggregate(rows),'deployed_ppo_reference':{'seed':meta['training_seed'],'steps':meta['training_steps'],'initialization':meta['initialization'],'metrics':evaluate_policy(greedy_numpy(deployed),cohort)},
            'rule_reference':evaluate_policy(contextual_rules,cohort),
            'note':'Equal-budget controlled study; simulator only; no human approval or real commercial actions. Deployed PPO has a different training history and is a separate reference.'}
    (args.output/'comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    if args.publish_dashboard:
        # Generated, aggregate-only UI data; per-seed raw metrics remain in JSON.
        publish_dashboard(report)
    print(json.dumps(report['comparison'],indent=2),flush=True)


if __name__=='__main__': main()
