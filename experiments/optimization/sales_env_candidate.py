"""Synthetic B2B finite-horizon MDP; coefficients are hypotheses, not CRM calibration."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

ACTIONS = ("Email", "Call", "Demo", "Wait", "Disqualify")
FIELDS = ("engagement", "interest", "budget", "readiness", "fatigue", "remaining_time")
COSTS = (.25, .8, 1.6, .15, 0.)
PROFILES = {
    "cold": (.15,.25,1,.15,.1,1),
    "interested": (.65,.75,1,.45,.15,1),
    "ready": (.8,.9,1,.9,.1,.6),
    "no_budget": (.65,.8,.4,.75,.15,1),
    "fatigued": (.65,.8,1,.65,.85,1),
    "urgent": (.65,.85,1,.8,.25,.15),
    "contradictory": (.85,.2,1,.15,.3,1),
}

class SalesEnvCandidate(gym.Env):
    metadata = {"render_modes": []}
    max_steps = 20
    def __init__(self, shaping=0., gamma=.99, sensitivity=1.):
        super().__init__()
        self.shaping, self.gamma, self.sensitivity = shaping, gamma, sensitivity
        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.Box(0.,1.,(6,),dtype=np.float32)
        self.state = None
        self.done = False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if "state" in options:
            s = np.asarray(options["state"], dtype=np.float32)
            if not self.observation_space.contains(s):
                raise ValueError("Invalid initial state")
            if s[5] <= 0:
                raise ValueError("Expired cycle cannot start an episode")
            s = s.copy()
        else:
            # Synthetic mix covering early, late, fatigued, and unaffordable leads.
            rng = self.np_random
            s = np.array([rng.beta(2,2),rng.beta(2,2),
                1. if rng.random()<.65 else rng.uniform(.05,.95),
                rng.beta(1.8,2.5),rng.beta(1.3,3),rng.uniform(.15,1)], np.float32)
        # Remaining time is the observable finite-horizon clock, not a hidden counter.
        s[5] = int(np.clip(round(float(s[5])*20),1,20))/20
        self.state, self.done = s, False
        return s.copy(), {}

    @staticmethod
    def potential(s):
        e,i,b,r,f,t = s
        return float((.2*e+.35*i+.45*r-.15*f) * (b >= .999999))

    def probabilities(self, action):
        e,i,b,r,f,t = map(float,self.state)
        base = (.36+.38*e+.12*i, .20+.35*e+.35*i,
                .10+.20*e+.36*i+.26*r)[action]
        pos = float(np.clip(base*(1-.68*f)*self.sensitivity,.01,.98))
        neg = (1-pos)*(.13+.55*f)
        return np.array([pos,1-pos-neg,neg])

    def step(self, action):
        if self.done or self.state is None: raise RuntimeError("Reset required")
        if not self.action_space.contains(action): raise ValueError("Invalid action")
        a = int(action)
        before = self.state.copy()
        e,i,b,r,f,t = map(float,before)
        affordable = b >= .999999
        cost = COSTS[a]
        base = -cost
        outcome, reaction = "ongoing", None
        p_close = 0.
        if a < 3:
            reaction = int(self.np_random.choice(3,p=self.probabilities(a)))
            # Gains vanish near saturation; fatigue suppresses response, not action counts.
            if reaction == 0:
                if a == 0:
                    e += .32*(1-e); i += .15*(1-i); r += .04*(1-r)
                elif a == 1:
                    i += .34*(1-i); r += .30*(1-r); e += .12*(1-e)
                else:
                    r += (.12+.45*i)*(1-r); i += .10*(1-i)
            elif reaction == 2:
                e -= (.025,.05,.06)[a]; i -= (.015,.055,.08)[a]
                r -= (0.,.025,.04)[a]
            f += (.07,.15,.20)[a]
            # No hard readiness=0.95 gate. Closing is probabilistic and depends on
            # pre-contact qualification; direct demo may work for a mature lead.
            if affordable and a in (1,2) and reaction == 0:
                old_e,old_i,_,old_r,old_f,_ = map(float,before)
                maturity = old_i*old_r
                fit = (.14+.60*maturity) if a==1 else (.08+.80*maturity)
                p_close = float(np.clip(fit*maturity*(.55+.45*old_e)*(1-.7*old_f)*self.sensitivity,0,.95))
                if self.np_random.random() < p_close:
                    outcome, base = "conversion", base+40.
            if outcome=="ongoing" and reaction==2:
                if self.np_random.random() < .50*max(0.,min(f,1)-.50):
                    outcome, base = "churn", base-25.
        elif a == 3:
            f -= .24
            # Time passes even without contact; no reward for waiting.
        else:
            outcome = "unjustified_disqualification" if affordable else "qualified_disqualification"
            base += -35. if affordable else 0.
        t = max(0,round(t*20)-1)/20
        if outcome=="ongoing" and t<=0:
            outcome, base = "timeout", base-15.
        self.state = np.clip([e,i,b,r,f,t],0.,1.).astype(np.float32)
        self.done = outcome!="ongoing"
        # Potential-based shaping: terminal potential is zero; no action rarity bonus.
        shaping = self.shaping*(self.gamma*(0. if self.done else self.potential(self.state))-self.potential(before))
        info = dict(outcome=outcome,action=ACTIONS[a],reaction=reaction,cost=cost,
                    base_reward=base,shaping_reward=shaping,p_close=p_close)
        return self.state.copy(),float(base+shaping),self.done,False,info
