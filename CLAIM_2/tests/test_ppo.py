import numpy as np
import pytest
import torch

from algorithms.ppo import PPO, clipped_policy_loss, combine_advantages, gae
from common.collector import Transition
from common.config import load_config


def test_gae_boundaries_and_partial_parallel_rollout():
    v = np.array([1., 9., 2.])
    next_v = np.array([2., 10., 3.])
    stream = [0, 1, 0]
    a, r = gae([1., 1., 2.], v, next_v, [0., 1., 1.], stream, .5, 1.)
    np.testing.assert_allclose(a, [0., -3., 1.5])
    np.testing.assert_allclose(r, [1., 6., 3.5])
    a, _ = gae([1., 1., 2.], v, next_v, [1., 1., 1.], stream, .5, 1.)
    np.testing.assert_allclose(a, [1.75, -3., 1.5])


def test_policy_clips_both_signs_and_normalizes_after_combining():
    a = combine_advantages(torch.tensor([2., -1.]), torch.tensor([1., -2.]), 2, 1, False)
    torch.testing.assert_close(a, torch.tensor([5., -4.]))
    loss, _ = clipped_policy_loss(torch.tensor([1.5, .5]).log(), torch.zeros(2), a, .2)
    assert loss.item() == pytest.approx(-(6. - 3.2) / 2)


@pytest.mark.parametrize("rnd", [False, True])
def test_ppo_real_update(rnd):
    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    p = PPO(3, load_config("ppo", overrides={"smoke": True, "rnd": rnd}), "cpu")
    obs = rng.integers(0, 256, (2, 4, 84, 84), dtype=np.uint8)
    acts, old = p.act(obs)
    transitions = [Transition(obs[j], acts[j], obs[j], obs[1-j], 1., 1., False,
                              False, 1., 1., j, 4, 1, None) for j in range(2)]
    initial = p.actor.bias.detach().clone()
    initial_value = p.ext.bias.detach().clone()
    stats, count = p.optimize(transitions, old, np.array([1., 2.]), 0, rng)
    assert count == 1 and np.isfinite(stats["loss"])
    assert ("critic_loss/i" in stats) == rnd
    assert not torch.equal(initial, p.actor.bias) and not torch.equal(initial_value, p.ext.bias)


@pytest.mark.parametrize("terminated,truncated", [(True, False), (False, True)])
def test_ppo_wires_both_masks_to_real_reset_successor(monkeypatch, terminated, truncated):
    p = PPO(3, load_config("ppo", overrides={"smoke": True, "rnd": True}), "cpu")
    obs = np.full((4, 84, 84), 1, np.uint8)
    final = np.full_like(obs, 99)
    reset = np.full_like(obs, 2)

    def values(x):
        pixels = x[:, 0, 0, 0].astype(np.float32)
        assert not (pixels == 99).any()
        return pixels, 3 * pixels

    monkeypatch.setattr(p, "values", values)
    action, old = p.act(obs[None])
    transition = Transition(obs, action.item(), final, reset, 9., 1., terminated,
                            truncated, 0., 1., 0, 3, 5, 1)
    stats, _ = p.optimize([transition], old, [3.], 0, np.random.default_rng(42))
    assert stats["target/e"] == pytest.approx(1.)
    assert stats["target/i"] == pytest.approx(8.94)
