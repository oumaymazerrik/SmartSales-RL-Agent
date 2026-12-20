"""Standalone PPO with resumable rollout-boundary checkpoints."""
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from .sales_env_candidate import SalesEnvCandidate
from .test_policies import evaluate

class ActorCritic(nn.Module):
    def __init__(self,width=64):
        super().__init__()
        self.actor=nn.Sequential(nn.Linear(6,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,5))
        self.critic=nn.Sequential(nn.Linear(6,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
        for net in (self.actor,self.critic):
            for layer in net:
                if isinstance(layer,nn.Linear):
                    nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                    nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.actor[-1].weight,gain=.01)
        nn.init.orthogonal_(self.critic[-1].weight,gain=1.)

    def forward(self,x):
        return self.actor(x),self.critic(x).squeeze(-1)

def gae(rewards,values,next_values,terminated,done,gamma=.99,lam=.95):
    adv=np.zeros(len(rewards),np.float32)
    carry=0.
    for k in reversed(range(len(rewards))):
        delta=rewards[k]+gamma*next_values[k]*(not terminated[k])-values[k]
        carry=delta+gamma*lam*(not done[k])*carry
        adv[k]=carry
    return adv,adv+np.asarray(values,np.float32)

def policy_for(model, greedy=True):
    # Fast CPU NumPy inference, equivalent to the actor's linear/tanh layers.
    params=[(l.weight.detach().cpu().numpy().copy(),l.bias.detach().cpu().numpy().copy())
            for l in model.actor if isinstance(l,nn.Linear)]
    def policy(s,t,rng):
        z=np.asarray(s,np.float32)
        for j,(w,b) in enumerate(params):
            z=w@z+b
            if j<len(params)-1: z=np.tanh(z)
        p=np.exp(z.astype(np.float64)-z.max()); p/=p.sum()
        return (int(p.argmax() if greedy else rng.choice(5,p=p)),p)
    return policy

def atomic_save(obj,path):
    tmp=path.with_suffix(".tmp")
    torch.save(obj,tmp); tmp.replace(path)

def train(cfg,seed,steps,path,eval_start,eval_episodes=100,device="cpu"):
    path=Path(path); path.mkdir(parents=True,exist_ok=True)
    gamma=cfg.get("gamma",.99); lam=cfg.get("lam",.95)
    rollout=cfg.get("rollout",1024); batch=cfg.get("batch",128)
    epochs=cfg.get("epochs",6); clip=cfg.get("clip",.2)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device=="cuda": torch.cuda.manual_seed_all(seed)
    model=ActorCritic(cfg.get("width",64)).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=cfg["lr"],eps=1e-5)
    env_class=SalesEnvCandidate
    if cfg.get("environment","candidate")=="contextual":
        from .sales_env_contextual import SalesEnvContextual
        env_class=SalesEnvContextual
    elif cfg.get("environment","candidate")!="candidate":
        raise ValueError("Unknown environment")
    env=env_class(shaping=cfg["shaping"],gamma=gamma)
    obs,_=env.reset(seed=seed)
    total=0; history=[]; ep_log=[]; ep_reward=0.; ep_len=0
    ckpt=path/"latest.pt"
    if ckpt.exists():
        state=torch.load(ckpt,map_location="cpu",weights_only=False)
        if state["cfg"]!=cfg or state["seed"]!=seed or state["steps"]!=steps:
            raise ValueError("Resume configuration mismatch")
        model.load_state_dict(state["model"]); opt.load_state_dict(state["optimizer"])
        total=state["total"]; history=state["history"]; ep_log=state["episodes"]
        obs=state["obs"]; env.state=obs.copy(); env.done=False
        env.np_random.bit_generator.state=state["env_rng"]
        torch.set_rng_state(state["torch_rng"])
        if device=="cuda": torch.cuda.set_rng_state_all(state["cuda_rng"])
        ep_reward,ep_len=state["episode_partial"]
    if not ckpt.exists() and cfg.get("warm_start",False):
        # Behavior cloning initializes the actor only; subsequent PPO has no
        # imitation objective, action-frequency constraints or action masks.
        if cfg.get("environment")!="contextual":
            raise ValueError("Warm start only defined for contextual environment")
        teacher_env=env_class()
        samples=[]
        for k in range(6000):
            state,_=teacher_env.reset(seed=seed*10000+k)
            samples.append(state)
        x_init=np.asarray(samples,dtype=np.float32)
        e,i,b,r,f,t=x_init.T
        y=np.where(b<.999999,4,np.where((f>.49)&(t>.05),3,
            np.where((i>.62)&(r>.55),2,np.where((e<.50)&(t>.10),0,1))))
        xt=torch.as_tensor(x_init,device=device)
        yt=torch.as_tensor(y,dtype=torch.long,device=device)
        pre=torch.optim.Adam(model.actor.parameters(),lr=.001)
        for _ in range(18):
            for ids in torch.randperm(len(xt),device=device).split(128):
                loss=nn.functional.cross_entropy(model.actor(xt[ids]),yt[ids])
                pre.zero_grad(); loss.backward(); pre.step()
        with torch.no_grad():
            acc=float((model.actor(xt).argmax(-1)==yt).float().mean().item())
        (path/"warm_start.json").write_text(json.dumps({"examples":len(xt),"epochs":18,
             "training_accuracy":acc,"teacher":"synthetic contextual rule; not used during PPO"},
             indent=2),encoding="utf-8")
        print("WARM START",cfg["name"],seed,"teacher training accuracy",acc,flush=True)
    while total<steps:
        buf=[]
        for _ in range(min(rollout,steps-total)):
            with torch.no_grad():
                logits,val=model(torch.as_tensor(obs,device=device))
                dist=Categorical(logits=logits); a=dist.sample()
                logp=dist.log_prob(a).item()
            nxt,r,term,trunc,info=env.step(int(a.item()))
            with torch.no_grad():
                nv=0. if term else model(torch.as_tensor(nxt,device=device))[1].item()
            done=term or trunc
            buf.append((obs.copy(),int(a.item()),logp,r,val.item(),nv,term,done))
            total+=1; ep_reward+=r; ep_len+=1
            if done:
                ep_log.append(dict(step=total,reward=ep_reward,length=ep_len,outcome=info["outcome"]))
                obs,_=env.reset(); ep_reward=0.; ep_len=0
            else: obs=nxt
        x,a,old,r,v,nv,term,done=zip(*buf)
        adv,ret=gae(r,v,nv,term,done,gamma,lam)
        def tensor(x,dtype=torch.float32): return torch.as_tensor(np.asarray(x),dtype=dtype,device=device)
        x,a,old,adv,ret=tensor(x),tensor(a,torch.long),tensor(old),tensor(adv),tensor(ret)
        adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
        metrics=[]
        for _ in range(epochs):
            for idx in torch.randperm(len(buf),device=device).split(batch):
                logits,val=model(x[idx]); dist=Categorical(logits=logits)
                logratio=dist.log_prob(a[idx])-old[idx]; ratio=logratio.exp()
                pg=-torch.minimum(ratio*adv[idx],ratio.clamp(1-clip,1+clip)*adv[idx]).mean()
                vf=(val-ret[idx]).square().mean()
                entropy=dist.entropy().mean()
                loss=pg+cfg.get("value_coef",.5)*vf-cfg["entropy"]*entropy
                if not torch.isfinite(loss): raise FloatingPointError("Nonfinite PPO loss")
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),.5); opt.step()
                metrics.append([pg.item(),vf.item(),entropy.item(),(ratio-1-logratio).mean().item()])
        last=ep_log[-100:]
        pg,vf,ent,kl=np.mean(metrics,axis=0)
        row=dict(step=total,policy_loss=pg,value_loss=vf,entropy=ent,kl=kl,
                 mean_reward=np.mean([x["reward"] for x in last]) if last else None,
                 conversion_rate=100*np.mean([x["outcome"]=="conversion" for x in last]) if last else None,
                 churn_rate=100*np.mean([x["outcome"]=="churn" for x in last]) if last else None)
        if len(history)%10==0 or total==steps:
            row["evaluation"]=evaluate(policy_for(model),start=eval_start,episodes=min(50,eval_episodes),env_factory=env_class)
        history.append(row)
        atomic_save(dict(cfg=cfg,seed=seed,steps=steps,total=total,model=model.state_dict(),
                         optimizer=opt.state_dict(),history=history,episodes=ep_log,obs=obs,
                         env_rng=env.np_random.bit_generator.state,torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all() if device=="cuda" else [],
                         episode_partial=(ep_reward,ep_len)),ckpt)
        (path/"history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
        if row.get("evaluation"): print(cfg["name"],seed,total,steps,"conversion",row["evaluation"]["conversion_rate"],flush=True)
    # Final evaluation is deliberately outside training; same environment seeds for both modes.
    result={mode:evaluate(policy_for(model,greedy=mode=="greedy"),start=eval_start,episodes=eval_episodes,keep_examples=True,env_factory=env_class)
            for mode in ("greedy","stochastic")}
    (path/"evaluation.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return model,result
