"""Reward response sanity check, not an additional research environment."""
import numpy as np
import pytest
import torch

from common.collector import Transition
from common.config import load_config
from common.replay_buffer import Batch
from train import AGENTS


@pytest.mark.parametrize("algo", ["ppo", "dqn", "discrete_sac"])
def test_learners_prefer_rewarding_action_in_terminal_bandit(algo):
    torch.manual_seed(70)
    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    cfg = load_config(algo, overrides=dict(smoke=True, batch_size=8, anneal_lr=False,
                                            learning_rate=.001, critic_lr=.001, autotune=False))
    agent = AGENTS[algo](2, cfg, "cpu")
    # Identical observation for both actions: only their terminal rewards differ.
    obs = rng.integers(0, 256, (4, 84, 84), dtype=np.uint8)
    x = torch.from_numpy(np.stack([obs] * 8))
    a = torch.arange(8) % 2
    r = (2 * a - 1).float()
    mask = torch.zeros(8)
    batch = Batch(x, x, a, r, mask.bool().logical_not(), mask.bool(), mask,
                  torch.ones(8), torch.arange(8))
    for _ in range(12):
        if algo == "ppo":
            transitions = [Transition(obs, action.item(), obs, obs, reward.item(), reward.item(),
                                      True, False, 0., 1., 0, 4, 1, 1)
                           for action, reward in zip(a, r)]
            with torch.no_grad():
                old = agent(x)[0].log_softmax(-1).gather(1, a[:, None]).squeeze(1).numpy()
            stats, _ = agent.optimize(transitions, old, [], 0, rng)
        else:
            stats, _ = agent.optimize(batch, None)
        assert np.isfinite(stats["loss"])
    act, _ = agent.act(obs[None], greedy=True)
    assert act.item() == 1
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in agent.parameters())
