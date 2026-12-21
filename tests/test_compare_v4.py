import numpy as np
import torch

from experiments.optimization.compare_v4 import q_targets, train, ALGORITHMS, evaluate_policy
from experiments.optimization.train_ppo import ActorCritic
from crm_simulation.evaluate_cohorts import greedy_numpy
from experiments.optimization.compare_v4 import numpy_network


def test_dqn_ddqn_targets_are_distinct():
    online=torch.tensor([[9.,2.,1.],[9.,2.,1.]])
    target=torch.tensor([[1.,5.,2.],[1.,5.,2.]])
    rewards=torch.tensor([0.,7.]); terminal=torch.tensor([0.,1.])
    assert torch.allclose(q_targets(online,target,rewards,terminal,False,gamma=.9),torch.tensor([4.5,7.]))
    assert torch.allclose(q_targets(online,target,rewards,terminal,True,gamma=.9),torch.tensor([.9,7.]))


def test_all_algorithms_can_train_and_run_v4():
    torch.set_num_threads(1)
    cohort=[('sample1',np.array([.5,.7,1.,.8,.1,.5],np.float32)),
            ('sample2',np.array([.5,.7,1.,.8,.1,0.],np.float32))]
    for algorithm in ALGORITHMS:
        model=train(algorithm,1,520)
        assert all(torch.isfinite(p).all() for p in model.parameters())
        if isinstance(model,ActorCritic): policy=greedy_numpy(model)
        else:
            predict=numpy_network(model)
            policy=lambda s,t,rng: int(predict(s).argmax())
        metrics=evaluate_policy(policy,cohort)
        assert metrics['prospects']==2 and metrics['active']==1
        assert metrics['outcomes']['expired_initial']==1
        assert sum(metrics['outcomes'].values())==2
