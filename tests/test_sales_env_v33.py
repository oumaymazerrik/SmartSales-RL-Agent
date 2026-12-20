import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from experiments.v3_3.sales_env_v33 import SalesEnvV33

def test_gym():
    check_env(SalesEnvV33(), skip_render_check=True)

def test_reproducible():
    a,b=SalesEnvV33(),SalesEnvV33()
    assert np.array_equal(a.reset(seed=9)[0],b.reset(seed=9)[0])

@pytest.mark.parametrize("action",[0,1,2])
def test_probabilities(action):
    env=SalesEnvV33();env.reset(seed=42)
    p=env.get_probabilities(action)
    assert np.all(p>=0) and np.isclose(p.sum(),1)

def test_call_fatigue_dampening():
    env=SalesEnvV33();env.reset(seed=42)
    env.state=np.array([.5,.6,.6,.6,.1,1],dtype=np.float32)
    low=env.get_probabilities(1)[0]
    env.state[4]=.9
    assert env.get_probabilities(1)[0]<low

def test_call_improves_state(monkeypatch):
    env=SalesEnvV33();env.reset(seed=42)
    env.state=np.array([.5,.4,.8,.5,.1,1],dtype=np.float32)
    monkeypatch.setattr(env,"sample_reaction",lambda _: "positive")
    s,*_=env.step(1)
    assert s[1]>.4 and s[3]>.5

def test_demo_requires_qualification_probability():
    env=SalesEnvV33();env.reset(seed=42)
    env.state=np.array([.5,.1,.8,.1,.1,1],dtype=np.float32)
    early=env.get_probabilities(2)[0]
    env.state=np.array([.5,.9,.8,.9,.1,1],dtype=np.float32)
    assert env.get_probabilities(2)[0]>early

def test_call_can_convert_if_mature(monkeypatch):
    env=SalesEnvV33();env.reset(seed=42)
    env.state=np.array([.8,.85,.9,.96,.1,1],dtype=np.float32)
    monkeypatch.setattr(env,"sample_reaction",lambda _: "positive")
    _,_,terminated,_,info=env.step(1)
    assert terminated and info["outcome"]=="conversion"

def test_fatigued_call_cannot_convert(monkeypatch):
    env=SalesEnvV33();env.reset(seed=42)
    env.state=np.array([.8,.85,.9,.96,.8,1],dtype=np.float32)
    monkeypatch.setattr(env,"sample_reaction",lambda _: "positive")
    _,_,terminated,_,info=env.step(1)
    assert not terminated and info["outcome"]=="ongoing"

def test_budget_blocks_conversion(monkeypatch):
    env=SalesEnvV33();env.reset(seed=42)
    env.state=np.array([.8,.9,.1,.96,.1,1],dtype=np.float32)
    monkeypatch.setattr(env,"sample_reaction",lambda _: "positive")
    _,_,terminated,_,info=env.step(2)
    assert not terminated

def test_terminated_is_final():
    env=SalesEnvV33();env.reset(seed=42);env.step(4)
    with pytest.raises(RuntimeError):
        env.step(1)
