from zipfile import ZipFile

import numpy as np
import pytest
import torch

from algorithms.dqn import DQN, bellman_targets
from common import checkpoint
from common.collector import Transition
from common.config import load_config
from common.replay_buffer import ReplayBuffer


def test_shared_argmax_and_terminal_intrinsic():
    e = torch.tensor([[5., 1.], [5., 1.]], requires_grad=True)
    i = torch.tensor([[0., 9.], [9., 20.]])
    target_e, target_i = bellman_targets((e, i), torch.tensor([1., 2.]), torch.tensor([4., 4.]),
                                         torch.tensor([1., 0.]), torch.ones(2), .5, .25, 2., 1.)
    torch.testing.assert_close(target_e, torch.tensor([1.5, 2.]))
    torch.testing.assert_close(target_i, torch.tensor([6.25, 9.]))
    assert not target_e.requires_grad
    base, missing = bellman_targets((e, None), torch.ones(2), None, torch.tensor([1., 0.]),
                                    torch.ones(2), .5, .25, 2., 0.)
    torch.testing.assert_close(base, torch.tensor([3.5, 1.]))
    assert missing is None


def test_replay_wrap_flags_dtype_and_alignment():
    b = ReplayBuffer(2, (4, 84, 84))
    for t in range(3):
        x = np.full((4, 84, 84), t, np.uint8)
        b.add(Transition(x, t, x + 10, x + 20, t, t, False, bool(t % 2),
                         float(not t % 2), 1., t % 2, 4, 1, None), t)
    assert (b.size, b.cursor, b.allocated_bytes) == (2, 1, 2 * (2 * 4 * 84**2 + 30))
    batch = b.sample(2, np.random.default_rng(42), "cpu")
    assert batch.obs.dtype == torch.uint8 and batch.obs.shape == (2, 4, 84, 84)
    assert torch.equal(batch.obs[:, 0, 0, 0].long(), batch.action)
    assert torch.equal(batch.next_obs[:, 0, 0, 0].long(), batch.action + 20)
    assert torch.equal(batch.truncated, batch.action.bool() & (batch.action == 1))
    torch.testing.assert_close(batch.mask_e, (~batch.truncated).float())
    assert batch.mask_i.all() and batch.step.min() >= 1
    other = ReplayBuffer(2, (4, 84, 84))
    other.load_state_dict(b.state_dict())
    np.testing.assert_array_equal(other.arrays["next_obs"], b.arrays["next_obs"])


def test_replay_checkpoint_streams_only_populated_tensor_storage_and_rejects_bad_shape(tmp_path):
    replay = ReplayBuffer(64, (4, 84, 84))
    for t in range(2):
        x = np.full((4, 84, 84), 10 + t, np.uint8)
        replay.add(Transition(x, t, x + 1, x + 2, t, t, False, False, 1, 1, 0, 4, 1, None), t)
    path = tmp_path / "replay.pt"
    checkpoint.atomic_save({"version": 1, "replay": replay.state_dict()}, path)
    with ZipFile(path) as archive:
        storage = [part.file_size for part in archive.infolist() if "/data/" in part.filename]
        assert sum(storage) == 2 * replay.allocated_bytes // replay.capacity
    state = checkpoint.load(path)["replay"]
    legacy = state | {"arrays": {key: value.numpy() for key, value in state["arrays"].items()}}
    for snapshot in (state, legacy):
        other = ReplayBuffer(replay.capacity, (4, 84, 84))
        other.load_state_dict(snapshot)
        assert other.cursor == len(other) == 2
        np.testing.assert_array_equal(other.arrays["next_obs"][:2], replay.arrays["next_obs"][:2])
    malformed = legacy | {"arrays": legacy["arrays"] | {"obs": legacy["arrays"]["obs"][:1]}}
    before = other.arrays["obs"][:2].copy()
    with pytest.raises(ValueError, match="obs: shape or dtype"):
        other.load_state_dict(malformed)
    assert other.cursor == len(other) == 2
    np.testing.assert_array_equal(other.arrays["obs"][:2], before)


def test_dqn_learns_and_syncs():
    torch.set_num_threads(2)
    c = load_config("dqn", overrides={"smoke": True, "rnd": True})
    dqn = DQN(3, c, "cpu")
    assert dqn.epsilon(0) == 1 and np.isclose(dqn.epsilon(10000), .01)
    obs = np.zeros((2, 4, 84, 84), np.uint8)
    rng = np.random.default_rng(12)
    assert np.array_equal(dqn.act(obs, rng=rng)[0],
                          (lambda r: (r.random(2), r.integers(3, size=2))[1])(np.random.default_rng(12)))
    b = ReplayBuffer(2, obs.shape[1:])
    for t in range(2):
        b.add(Transition(obs[t], 0, obs[t], obs[t], 1, 1, False, False, 1, 1, t, 4, 1, None), t)
    target = dqn.target.ext.bias.clone()
    stats, count = dqn.optimize(b.sample(2, rng, "cpu"), torch.ones(2))
    assert count == 1 and np.isfinite(stats["loss"])
    assert torch.equal(target, dqn.target.ext.bias) and not torch.equal(target, dqn.online.ext.bias)
    assert all(p.grad is None for p in dqn.target.parameters())
    dqn.sync()
    assert torch.equal(dqn.target.ext.bias, dqn.online.ext.bias)
