"""Tests for the intrinsic-reward normalization in ppo_rnd.py (`--int-reward-norm`)."""

import numpy as np
import pytest

from ppo_rnd import Args
from rnd import RewardForwardFilter, RunningMeanStd, update_int_reward_rms

# curiosity rewards of one rollout, shape (num_steps=3, num_envs=2)
REWARDS = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
GAMMA = 0.5


def expected_rms(values: np.ndarray, count: int) -> RunningMeanStd:
    rms = RunningMeanStd()
    rms.update_from_moments(values.mean(), values.var(), count)
    return rms


def test_default_is_paper():
    assert Args().int_reward_norm == "paper"


def test_paper_filters_over_time_and_counts_all_rewards():
    rff, rms = RewardForwardFilter(GAMMA), RunningMeanStd()
    update_int_reward_rms(REWARDS, rff, rms, "paper")
    # per env, discounted sum over time: env0 1, 3.5, 6.75; env1 2, 5, 8.5
    filtered = np.array([[1.0, 2.0], [3.5, 5.0], [6.75, 8.5]])
    np.testing.assert_allclose(rff.rewems, filtered[-1])
    exp = expected_rms(filtered.ravel(), count=6)
    assert rms.mean == pytest.approx(exp.mean) and rms.var == pytest.approx(exp.var)
    assert rms.count == pytest.approx(1e-4 + 6)  # num_steps * num_envs values
    # the filter continues over time in the next rollout
    update_int_reward_rms(REWARDS, rff, rms, "paper")
    np.testing.assert_allclose(rff.rewems, [6.75 * GAMMA**3 + 1 * GAMMA**2 + 3 * GAMMA + 5,
                                            8.5 * GAMMA**3 + 2 * GAMMA**2 + 4 * GAMMA + 6])


def test_cleanrl_filters_over_envs_and_counts_envs():
    rff, rms = RewardForwardFilter(GAMMA), RunningMeanStd()
    update_int_reward_rms(REWARDS, rff, rms, "cleanrl")
    # the reference iterates over curiosity_rewards.T, i.e. over envs: env0's rewards over
    # time, then 0.5 * that + env1's rewards over time
    filtered = np.array([[1.0, 3.0, 5.0], [2.5, 5.5, 8.5]])
    np.testing.assert_allclose(rff.rewems, filtered[-1])
    exp = expected_rms(filtered.ravel(), count=2)
    assert rms.mean == pytest.approx(exp.mean) and rms.var == pytest.approx(exp.var)
    assert rms.count == pytest.approx(1e-4 + 2)  # num_envs


def test_running_mean_std_matches_numpy():
    rng = np.random.default_rng(0)
    data = rng.normal(3.0, 2.0, size=(1000, 4))
    rms = RunningMeanStd(shape=(4,))
    for chunk in np.split(data, 10):
        rms.update(chunk)
    np.testing.assert_allclose(rms.mean, data.mean(0), rtol=1e-5)
    np.testing.assert_allclose(rms.var, data.var(0), rtol=1e-3)


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        update_int_reward_rms(REWARDS, RewardForwardFilter(GAMMA), RunningMeanStd(), "other")
