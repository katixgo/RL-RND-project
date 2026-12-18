import math

import numpy as np
import pytest
import torch

from algorithms.discrete_sac import DiscreteSAC, actor_loss, joint_targets, temperature_loss
from common.config import load_config
from common.replay_buffer import Batch


def test_joint_clipping_selects_per_action_and_uses_masks_discounts():
    e1 = torch.tensor([[2., 8.], [2., 8.]])
    e2 = torch.tensor([[7., 4.], [7., 4.]])
    i1 = torch.tensor([[7., 0.], [7., 0.]])
    i2 = torch.tensor([[1., 9.], [1., 9.]])
    p = torch.tensor([[.25, .75], [.25, .75]])
    e, i = joint_targets((e1, i1), (e2, i2), p.log(), torch.ones(2), torch.full((2,), 2.),
                         torch.tensor([1., 0.]), torch.ones(2), .5, .25, 2., 1., .4)
    h = -.25 * math.log(.25) - .75 * math.log(.75)
    # Row 0 combines [2,4] and [7,9]; row 1 chooses [1,0] for intrinsic.
    torch.testing.assert_close(e, torch.tensor([1. + .5 * (3.5 + .2 * h), 1.]))
    torch.testing.assert_close(i, torch.tensor([4.125, 2.0625]))
    # Direct independently calculated weighted pessimistic bootstrap.
    torch.testing.assert_close(2 * e + i, torch.tensor([4. + .25 * 3.75 + .75 * 6.25 + .2 * h,
                                                       4. + .25 * .25]))
    assert not e.requires_grad and not i.requires_grad


def test_baseline_reward_units_and_entropy():
    logp = torch.full((1, 2), -math.log(2.))
    e, i = joint_targets((torch.tensor([[2., 9.]]), None),
                         (torch.tensor([[4., 3.]]), None), logp, torch.ones(1), None,
                         torch.ones(1), torch.ones(1), .9, .99, 2., 0., .4)
    assert i is None and e.item() == pytest.approx(1. + .9 * (2.5 + .2 * math.log(2.)))


def test_exact_actor_and_alpha_losses_isolate_gradients():
    logits = torch.tensor([[math.log(3.), 0.]], requires_grad=True)
    score = torch.tensor([[2., 4.]], requires_grad=True)
    log_alpha = torch.tensor(math.log(.4), requires_grad=True)
    lp = logits.log_softmax(-1)
    loss = actor_loss(lp, score, log_alpha.exp())
    assert loss.item() == pytest.approx(.75 * (.4 * math.log(.75) - 2)
                                       + .25 * (.4 * math.log(.25) - 4))
    loss.backward()
    assert score.grad is None and log_alpha.grad is None and logits.grad.isfinite().all()
    temperature_loss(log_alpha, lp, .1).backward()
    assert log_alpha.grad.item() > 0
    log_alpha.grad = None
    temperature_loss(log_alpha, lp, .68).backward()
    assert log_alpha.grad.item() < 0


@pytest.mark.parametrize("rnd,autotune", [(True, True), (False, False)])
def test_sac_updates_twin_independence_and_sync(rnd, autotune):
    torch.set_num_threads(2)
    s = DiscreteSAC(3, load_config("discrete_sac", overrides=dict(smoke=True, rnd=rnd,
                                                                 autotune=autotune)), "cpu")
    assert s.q1.encoder[0].weight.data_ptr() != s.q2.encoder[0].weight.data_ptr()
    assert not torch.equal(s.q1.ext.weight, s.q2.ext.weight)
    obs = torch.zeros((2, 4, 84, 84), dtype=torch.uint8)
    flags = torch.tensor([False, True])
    batch = Batch(obs, obs, torch.zeros(2, dtype=torch.long), torch.ones(2), flags,
                  ~flags, torch.zeros(2), torch.ones(2), torch.arange(2))
    ext = s.q1.ext.bias.clone()
    actor = s.actor[-1].bias.clone()
    stats, updates = s.optimize(batch, torch.ones(2) if rnd else None)
    assert updates == 2 + autotune and all(np.isfinite(list(stats.values())))
    assert not torch.equal(ext, s.q1.ext.bias) and not torch.equal(actor, s.actor[-1].bias)
    assert torch.equal(ext, s.target1.ext.bias) and all(p.grad is None for p in s.target1.parameters())
    s.sync()
    assert torch.equal(s.q1.ext.bias, s.target1.ext.bias)
