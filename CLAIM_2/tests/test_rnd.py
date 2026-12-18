from types import SimpleNamespace

import numpy as np
import pytest
import torch

from common.normalization import IntrinsicScale, Moments
from common.rnd import RND


def test_moments_and_independent_continuing_traces():
    m = Moments()
    m.update([1, 2])
    m.update([3, 4])
    assert m.mean == 2.5 and m.variance == 1.25
    r = IntrinsicScale(2, .99, .001)
    scales = r.observe([1, 2], [0, 1])
    np.testing.assert_allclose(scales, [.001, .5])
    # Stream 0's next frame can be a reset frame; flags do not clear its history.
    r.observe([3], [0])
    np.testing.assert_allclose(r.traces, [3.99, 2])
    assert r.scale == pytest.approx(np.std([1, 2, 3.99]))
    grouped = IntrinsicScale(2, .99, .001)
    np.testing.assert_allclose(grouped.observe([1, 2, 3], [0, 1, 0]),
                               [.001, .5, r.scale])
    with pytest.raises(FloatingPointError):
        m.update([np.inf])


def test_rnd_training_schedule_replay_and_checkpoint():
    torch.set_num_threads(2)
    cfg = SimpleNamespace(num_envs=2, gamma_i=.99, rnd_reward_floor=.001, rnd_lr=.0003,
                          rnd_obs_floor=1., rnd_interval=3, rnd_batch_size=4,
                          rnd_sample_fraction=.75)
    r = RND(cfg, "cpu", 77, 88)
    r.warmup(np.stack([np.full((84, 84), 10), np.full((84, 84), 20)]))
    r.freeze()
    frames = np.full((4, 84, 84), 25, np.uint8)
    assert torch.all(r.inputs(frames) == 2)
    with pytest.raises(RuntimeError, match="frozen"):
        r.warmup(frames)
    frozen = [p.clone() for p in r.target.parameters()]
    q = np.repeat(frames[:, None], 4, axis=1)
    with pytest.raises(ValueError, match="one frame"):
        r.inputs(q)
    raw, bonus = r.collect(frames, [0, 1, 0, 1])
    assert np.isfinite(bonus).all() and (bonus >= 0).all() and (raw >= 0).all()
    assert (r.updates, r.samples, len(r.pending)) == (1, 2, 1)
    before = r.replay_bonus(q)
    for _ in range(8):
        r.train_predictor(frames)
    after = r.replay_bonus(q)
    assert not after.requires_grad and after.mean() < before.mean()
    assert r.reward.moments.count == 4 and r.obs.count == 2
    assert all(not p.requires_grad and p.grad is None and torch.equal(p, old)
               for p, old in zip(r.target.parameters(), frozen))
    cloned = RND(cfg, "cpu", 66, 99)
    cloned.load_state_dict(r.state_dict())
    torch.testing.assert_close(cloned.replay_bonus(q), after)
    np.testing.assert_array_equal(cloned.reward.traces, r.reward.traces)
    assert cloned.updates == 9 and cloned.samples == 34 and len(cloned.pending) == 1
    cloned.load_state_dict(r.state_dict(), new_segment=True)
    assert not cloned.reward.traces.any() and cloned.reward.moments.count == 4
