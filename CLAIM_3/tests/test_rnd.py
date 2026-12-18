"""Tests for the algorithm-independent RND interface in rnd.py."""

import numpy as np
import pytest
import torch

from rnd import ObsNormalizer, RNDModel, RunningMeanStd, intrinsic_reward, predictor_loss

N = 6


@pytest.fixture
def setup():
    torch.manual_seed(0)
    rnd_model = RNDModel(4, 18)
    frames = torch.from_numpy(np.random.default_rng(0).integers(0, 256, (N, 84, 84), dtype=np.uint8))
    obs_rms = RunningMeanStd(shape=(1, 1, 84, 84))
    obs_rms.update(frames.numpy().reshape(-1, 1, 84, 84).astype(np.float64))
    normalize_obs = ObsNormalizer(obs_rms, torch.device("cpu"))
    return rnd_model, normalize_obs(frames)


def test_obs_normalizer_shape_dtype_and_clip(setup):
    _, x = setup
    assert x.shape == (N, 1, 84, 84) and x.dtype == torch.float32
    assert x.min() >= -5 and x.max() <= 5


def test_intrinsic_reward_is_half_squared_error_without_grad(setup):
    rnd_model, x = setup
    r = intrinsic_reward(rnd_model, x)
    with torch.no_grad():
        expected = ((rnd_model.target(x) - rnd_model.predictor(x)) ** 2).sum(1) / 2
    assert r.shape == (N,) and not r.requires_grad
    torch.testing.assert_close(r, expected)


def test_predictor_loss_full_proportion_is_mean_mse(setup):
    rnd_model, x = setup
    loss = predictor_loss(rnd_model, x, update_proportion=1.0)
    with torch.no_grad():
        expected = ((rnd_model.predictor(x) - rnd_model.target(x)) ** 2).mean()
    torch.testing.assert_close(loss.detach(), expected.reshape(1))


def test_predictor_loss_mask_uses_torch_rng(setup):
    rnd_model, x = setup
    torch.manual_seed(1)
    loss = predictor_loss(rnd_model, x, update_proportion=0.5)
    torch.manual_seed(1)
    mask = (torch.rand(N) < 0.5).float()  # same draw as inside predictor_loss
    with torch.no_grad():
        per_sample = ((rnd_model.predictor(x) - rnd_model.target(x)) ** 2).mean(-1)
    expected = (per_sample * mask).sum() / max(mask.sum().item(), 1.0)
    torch.testing.assert_close(loss.detach(), expected.reshape(1))


def test_predictor_loss_trains_only_the_predictor(setup):
    rnd_model, x = setup
    predictor_loss(rnd_model, x, update_proportion=1.0).sum().backward()
    assert all(p.grad is not None for p in rnd_model.predictor.parameters())
    assert all(p.grad is None for p in rnd_model.target.parameters())


def test_predictor_loss_zero_proportion_is_zero(setup):
    rnd_model, x = setup
    assert predictor_loss(rnd_model, x, update_proportion=0.0).item() == 0.0
