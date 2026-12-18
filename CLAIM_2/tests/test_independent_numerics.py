import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from algorithms.discrete_sac import DiscreteSAC, actor_loss, joint_targets
from algorithms.dqn import DQN, bellman_targets
from algorithms.ppo import clipped_policy_loss, combine_advantages
from common.config import load_config
from common.replay_buffer import Batch
from common.rnd import RND
from train import AGENTS


def test_ppo_normalizes_combined_signal_and_has_zero_gradient_on_clipped_examples():
    ext = torch.tensor([2., 0., -3., 1.])
    intr = torch.tensor([1., -4., 1., 0.])
    combined = np.array([5., -4., -5., 2.])
    advantages = combine_advantages(ext, intr, 2., 1., True)
    np.testing.assert_allclose(advantages.numpy(), (combined - combined.mean()) / combined.std(),
                               rtol=1e-6)
    ratio = torch.tensor([1.5, .5, 1.4, .6])
    new = ratio.log().requires_grad_()
    loss, got_ratio = clipped_policy_loss(new, torch.zeros(4), advantages, .2)
    loss.backward()
    torch.testing.assert_close(got_ratio, ratio)
    torch.testing.assert_close(new.grad, torch.tensor(
        [0., 0., -1.4 * advantages[2].item() / 4, -.6 * advantages[3].item() / 4]))


def test_sac_actor_gradient_and_joint_target_against_scalar_oracles():
    logits = torch.tensor([[.2, -.8, 1.1]], dtype=torch.double, requires_grad=True)
    score = torch.tensor([[1.7, -2., 4.]], dtype=torch.double)
    alpha = torch.tensor(.43, dtype=torch.double)
    logp = logits.log_softmax(-1)
    actor_loss(logp, score, alpha).backward()
    prob = logp.detach().exp().numpy()[0]
    h = [.43 * math.log(p) - q for p, q in zip(prob, score.tolist()[0])]
    expected = [p * (value - np.dot(prob, h)) for p, value in zip(prob, h)]
    np.testing.assert_allclose(logits.grad.numpy()[0], expected, atol=1e-12)
    rng = np.random.default_rng(42)
    qe1, qi1, qe2, qi2 = rng.normal(size=(4, 5, 3))
    re, ri = rng.normal(size=(2, 5))
    me, mi = [1, 0, 1, 0, 1], [1, 1, 0, 0, 1]
    tensor = lambda a: torch.tensor(a, dtype=torch.double)
    e, i = joint_targets((tensor(qe1), tensor(qi1)), (tensor(qe2), tensor(qi2)),
                         logp.detach().expand(5, -1), tensor(re), tensor(ri),
                         tensor(me), tensor(mi), .8, .3, 2.5, .4, alpha)
    for row in range(5):
        de, di = .8 * me[row], .3 * mi[row]
        want = 2.5 * re[row] + .4 * ri[row]
        for action, p in enumerate(prob):
            ind = (row, action)
            want += p * (min(2.5 * de * qe1[ind] + .4 * di * qi1[ind],
                             2.5 * de * qe2[ind] + .4 * di * qi2[ind])
                         - de * .43 * math.log(p))
        assert 2.5 * e[row].item() + .4 * i[row].item() == pytest.approx(want, abs=1e-12)


@pytest.mark.parametrize("algo", ["dqn", "sac"])
def test_bellman_targets_reject_accidental_broadcasting(algo):
    q = (torch.zeros(2, 3), torch.zeros(2, 3))
    re = torch.zeros(2, 1)
    i, mask = torch.zeros(2), torch.ones(2)
    with pytest.raises(ValueError, match=r"reward_e must have shape \[batch\]"):
        if algo == "dqn":
            bellman_targets(q, re, i, mask, mask, .9, .8, 2., 1.)
        else:
            joint_targets(q, q, torch.zeros(2, 3), re, i, mask, mask, .9, .8, 2., 1., .4)


def test_rnd_scores_block_before_training_and_relabels_without_side_effects(monkeypatch):
    torch.set_num_threads(2)
    cfg = SimpleNamespace(num_envs=2, gamma_i=.5, rnd_reward_floor=.25, rnd_lr=.001,
                          rnd_obs_floor=1., rnd_interval=3, rnd_batch_size=3,
                          rnd_sample_fraction=1.)
    rnd = RND(cfg, "cpu", 77, 88)
    predictor = {"offset": 0}
    trained = []

    def errors(frames):
        return torch.as_tensor(frames[:, 0, 0], dtype=torch.float32) + predictor["offset"]

    def fit(frames):
        trained.append(sorted(frames[:, 0, 0].tolist()))
        predictor["offset"] = 100

    monkeypatch.setattr(rnd, "error", errors)
    monkeypatch.setattr(rnd, "train_predictor", fit)
    frames = np.broadcast_to(np.array([1, 4, 5, 2], dtype=np.uint8)[:, None, None],
                             (4, 84, 84)).copy()
    raw, bonus = rnd.collect(frames, [0, 1, 0, 1])
    np.testing.assert_array_equal(raw, [1., 4., 5., 102.])
    assert trained == [[1, 4, 5]]
    traces = [1., 4., 5.5, 104.]
    np.testing.assert_allclose(bonus, raw / [max(.25, np.std(traces[:i])) for i in range(1, 5)])
    replay = np.zeros((1, 4, 84, 84), np.uint8)
    replay[:, :-1] = 90
    replay[:, -1] = 7
    for _ in range(2):
        assert rnd.replay_bonus(replay).item() == pytest.approx(107. / np.std(traces))
    assert rnd.reward.moments.count == 4
    np.testing.assert_array_equal(rnd.reward.traces, [5.5, 104.])


@pytest.mark.parametrize("algo", ["ppo", "dqn", "discrete_sac"])
def test_optional_heads_do_not_shift_paired_base_weights_or_rng(algo):
    torch.set_num_threads(2)
    states, rng = [], []
    for use_rnd in (False, True):
        torch.manual_seed(77)
        learner = AGENTS[algo](4, load_config(algo, overrides={"rnd": use_rnd}), "cpu")
        states.append(learner.state_dict())
        rng.append(torch.get_rng_state())
    assert all(".intr." in f".{key}" for key in states[1].keys() - states[0].keys())
    assert all(torch.equal(value, states[1][key]) for key, value in states[0].items())
    assert torch.equal(*rng)


@pytest.mark.parametrize("algo", ["dqn", "sac", "rnd"])
def test_finite_loss_with_nonfinite_grad_does_not_mutate_optimizer(algo):
    torch.set_num_threads(2)
    if algo == "rnd":
        cfg = load_config("ppo", overrides={"rnd": True})
        learner = RND(cfg, "cpu", 1, 2)
        frames = np.ones((1, 84, 84), np.uint8)
        learner.warmup(frames)
        learner.freeze()
        module, opt = learner.predictor, learner.optimizer
        step = lambda: learner.train_predictor(frames)
    else:
        cfg = load_config("dqn" if algo == "dqn" else "discrete_sac")
        learner = (DQN if algo == "dqn" else DiscreteSAC)(3, cfg, "cpu")
        images = torch.zeros((2, 4, 84, 84), dtype=torch.uint8)
        flags = torch.zeros(2, dtype=torch.bool)
        batch = Batch(images, images, torch.zeros(2, dtype=torch.long), torch.ones(2),
                      flags, flags, torch.zeros(2), torch.ones(2), torch.arange(2))
        module, opt = ((learner.online, learner.optimizer) if algo == "dqn"
                       else (learner.q1, learner.q_opt))
        step = lambda: learner.optimize(batch, None)
    param = list(module.parameters())[-1]
    before = param.detach().clone()
    param.register_hook(lambda grad: torch.full_like(grad, float("inf")))
    with pytest.raises(RuntimeError, match="non-finite"):
        step()
    assert len(opt.state) == 0
    assert torch.equal(param, before)
