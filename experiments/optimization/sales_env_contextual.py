"""Contextual sales MDP experiment. Synthetic hypotheses, no CRM calibration."""
import numpy as np
from .sales_env_candidate import SalesEnvCandidate, ACTIONS, COSTS, PROFILES as OLD_PROFILES

PROFILES = dict(OLD_PROFILES, qualification=(.72,.48,1.,.25,.12,.85))

class SalesEnvContextual(SalesEnvCandidate):
    """Six observable variables, same costs and terminal utility as candidate v1.

    Email develops relationship prior to a call, Call qualifies, Demo
    resolves purchase questions. No action masks or action-frequency rewards.
    """
    def reset(self, *, seed=None, options=None):
        state, info = super().reset(seed=seed, options=options)
        # Explicit coverage of diverse sales stages; no CRM snapshots used to train.
        if not (options and "state" in options) and self.np_random.random() < .45:
            names=list(PROFILES)
            state=np.array(PROFILES[names[int(self.np_random.integers(len(names)))]],dtype=np.float32)
            state[[0,1,3,4]]=np.clip(state[[0,1,3,4]]+self.np_random.normal(0,.08,4),0,1)
            state[5]=np.clip(round((state[5]+self.np_random.uniform(-.1,.1))*20),1,20)/20
            self.state=state.copy()
        return state.copy(),info

    def probabilities(self, action):
        e,i,b,r,f,t=map(float,self.state)
        # Unsolicited calls are less likely to be accepted before engagement.
        # Demonstrations are welcomed when interest AND readiness are established.
        base=(.66-.20*e+.08*i,
              .045+.82*e**1.5+.08*i,
              .04+.88*(i*r)**.65)[action]
        pos=float(np.clip(base*(1-.65*f)*self.sensitivity,.005,.98))
        mismatch=(0., .23*(1-e), .30*(1-i*r))[action]
        neg=(1-pos)*np.clip(.10+.52*f+mismatch,0,.95)
        return np.array([pos,1-pos-neg,neg])

    def step(self, action):
        if self.done or self.state is None: raise RuntimeError("Reset required")
        if not self.action_space.contains(action): raise ValueError("Invalid action")
        a=int(action); before=self.state.copy()
        e,i,b,r,f,t=map(float,before)
        affordable=b>=.999999; cost=COSTS[a]; base=-cost
        outcome,reaction="ongoing",None; p_close=0.
        if a<3:
            reaction=int(self.np_random.choice(3,p=self.probabilities(a)))
            if reaction==0:
                if a==0:
                    # Asynchronous contact builds familiarity, then saturates.
                    e+=.60*(1-e); i+=.24*(1-i); r+=.025*(1-r)
                elif a==1:
                    # Qualification: discover needs and prepare for demonstration.
                    i+=.56*(1-i); r+=.42*(1-r); e+=.08*(1-e)
                else:
                    # Product demonstration: addresses readiness barriers.
                    r+=(.20+.55*i)*(1-r); i+=.12*(1-i)
            elif reaction==2:
                e-=(.015,.06,.07)[a]; i-=(.01,.055,.09)[a]; r-=(0.,.025,.04)[a]
            f+=(.055,.15,.20)[a]
            if affordable and a in (1,2) and reaction==0:
                oe,oi,_,orr,of,_=map(float,before)
                maturity=oi*orr
                # Phone closure remains possible, but richer product evidence
                # is particularly effective for mature prospects.
                p_close=float(np.clip((.025+.23*maturity if a==1 else .08+.88*maturity)
                    *maturity*(.60+.40*oe)*(1-.70*of)*self.sensitivity,0,.95))
                if self.np_random.random()<p_close:
                    outcome,base="conversion",base+40.
            if outcome=="ongoing" and reaction==2:
                if self.np_random.random()<.50*max(0.,min(f,1)-.50):
                    outcome,base="churn",base-25.
        elif a==3:
            f-=.24
        else:
            outcome="unjustified_disqualification" if affordable else "qualified_disqualification"
            base+=-35. if affordable else 0.
        t=max(0,round(t*20)-1)/20
        if outcome=="ongoing" and t<=0:
            outcome,base="timeout",base-15.
        self.state=np.clip([e,i,b,r,f,t],0.,1.).astype(np.float32)
        self.done=outcome!="ongoing"
        shaping=self.shaping*(self.gamma*(0. if self.done else self.potential(self.state))-self.potential(before))
        return self.state.copy(),float(base+shaping),self.done,False,dict(
            outcome=outcome,action=ACTIONS[a],reaction=reaction,cost=cost,base_reward=base,
            shaping_reward=shaping,p_close=p_close)
