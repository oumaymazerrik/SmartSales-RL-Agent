"""Run: python -m pytest tests/test_sales_env_v32.py -q"""
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from experiments.v3_2.sales_env_v32 import SalesEnvV32


def test_gymnasium_contract():
    check_env(SalesEnvV32(), skip_render_check=True)


def test_reset_is_reproducible():
    a, b = SalesEnvV32(), SalesEnvV32()
    assert np.array_equal(a.reset(seed=17)[0], b.reset(seed=17)[0])


@pytest.mark.parametrize("action", [0, 1, 2])
def test_reaction_probabilities(action):
    env = SalesEnvV32()
    env.reset(seed=12)
    p = env.get_probabilities(action)
    assert np.all(p >= 0)
    assert np.isclose(p.sum(), 1)


def test_premature_demo_has_lower_positive_probability():
    env = SalesEnvV32()
    env.reset(seed=1)
    env.state = np.array([0.4, 0.1, 0.8, 0.1, 0.1, 1], dtype=np.float32)
    early = env.get_probabilities(2)[0]
    env.state = np.array([0.4, 0.9, 0.8, 0.9, 0.1, 1], dtype=np.float32)
    prepared = env.get_probabilities(2)[0]
    assert early < prepared


def test_positive_email_builds_engagement_and_interest(monkeypatch):
    env = SalesEnvV32()
    env.reset(seed=1)
    env.state = np.array([.3, .3, .8, .2, .1, 1], dtype=np.float32)
    monkeypatch.setattr(env, "sample_reaction", lambda _: "positive")
    next_state, *_ = env.step(0)
    assert next_state[0] > .3 and next_state[1] > .3


def test_positive_call_builds_interest_and_readiness(monkeypatch):
    env = SalesEnvV32()
    env.reset(seed=1)
    env.state = np.array([.4, .4, .8, .5, .1, 1], dtype=np.float32)
    monkeypatch.setattr(env, "sample_reaction", lambda _: "positive")
    next_state, *_ = env.step(1)
    assert next_state[1] > .4 and next_state[3] > .5


def test_qualified_call_can_convert(monkeypatch):
    env = SalesEnvV32()
    env.reset(seed=1)
    env.state = np.array([.8, .9, .8, .90, .1, 1], dtype=np.float32)
    monkeypatch.setattr(env, "sample_reaction", lambda _: "positive")
    _, _, terminated, _, info = env.step(1)
    assert terminated and info["outcome"] == "conversion"


def test_weak_budget_cannot_convert(monkeypatch):
    env = SalesEnvV32()
    env.reset(seed=1)
    env.state = np.array([.8, .9, .2, .90, .1, 1], dtype=np.float32)
    monkeypatch.setattr(env, "sample_reaction", lambda _: "positive")
    _, _, terminated, _, info = env.step(1)
    assert not terminated and info["outcome"] == "ongoing"


def test_terminal_state_is_final():
    env = SalesEnvV32()
    env.reset(seed=1)
    env.step(4)
    with pytest.raises(RuntimeError):
        env.step(0)
