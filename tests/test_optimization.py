import numpy as np
from gymnasium.utils.env_checker import check_env
from experiments.optimization.sales_env_candidate import SalesEnvCandidate,PROFILES
from experiments.optimization.train_ppo import gae,ActorCritic,policy_for

def test_gym():
    check_env(SalesEnvCandidate(),skip_render_check=True)

def test_gae_bootstrap_truncation():
    adv,ret=gae([1,3],[2,4],[5,0],[False,True],[True,True],.9,.95)
    assert np.allclose(adv,[3.5,-1])
    assert np.allclose(ret,[5.5,3])

def test_clock_and_disqualify():
    e=SalesEnvCandidate()
    s,_=e.reset(seed=1,options={"state":PROFILES["urgent"]})
    for _ in range(3): s,r,done,trunc,info=e.step(3)
    assert done and not trunc and info["outcome"]=="timeout" and s[5]==0
    e.reset(seed=1,options={"state":PROFILES["no_budget"]})
    assert e.step(4)[4]["outcome"]=="qualified_disqualification"
    e.reset(seed=1,options={"state":PROFILES["ready"]})
    assert e.step(4)[4]["outcome"]=="unjustified_disqualification"

def test_seed_and_probability():
    a,b=SalesEnvCandidate(),SalesEnvCandidate()
    assert np.array_equal(a.reset(seed=41)[0],b.reset(seed=41)[0])
    for k in range(20):
        action=k%4
        if action<3:
            p=a.probabilities(action)
            assert np.all(p>=0) and np.isclose(p.sum(),1)
        x,y=a.step(action),b.step(action)
        assert np.array_equal(x[0],y[0]) and x[1:]==y[1:]
        if x[2]: break

def test_numpy_policy():
    import torch
    m=ActorCritic()
    s=np.array(PROFILES["ready"],np.float32)
    a,p=policy_for(m)(s,0,np.random.default_rng(0))
    expected=m(torch.tensor(s))[0].softmax(-1).detach().numpy()
    assert np.allclose(p,expected,atol=1e-6) and a==expected.argmax()

def test_contextual_gym_and_action_dynamics():
    from experiments.optimization.sales_env_contextual import SalesEnvContextual,PROFILES
    env=SalesEnvContextual()
    check_env(env,skip_render_check=True)
    env.reset(seed=2,options={"state":PROFILES["cold"]})
    assert env.probabilities(0)[0] > env.probabilities(1)[0]
    env.reset(seed=2,options={"state":PROFILES["ready"]})
    assert env.probabilities(2)[0] > .5
    for a in range(3):
        assert np.isclose(env.probabilities(a).sum(),1)
    env.reset(seed=2,options={"state":PROFILES["no_budget"]})
    assert env.step(4)[4]["outcome"]=="qualified_disqualification"
