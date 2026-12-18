import gymnasium as gym
import numpy as np
import pytest

from common.atari_env import make_atari, room_id, OBS_SHAPE, RepeatPool
from common.collector import Collector


def test_real_ale_and_18000_frame_cap():
    env = make_atari()
    try:
        obs, info = env.reset(seed=42)
        assert obs.shape == OBS_SHAPE and obs.dtype == np.uint8
        assert np.all(obs == obs[-1])
        assert info["episode_frame_number"] == 0
        assert env.action_space.n == len(env.unwrapped.get_action_meanings())
        assert env.unwrapped.ale.getFloat("repeat_action_probability") == pytest.approx(.25)
        assert env.unwrapped.ale.getInt("max_num_frames_per_episode") == 18_000
        assert room_id(env) == 1
        for i in range(4500):
            successor, reward, terminated, truncated, info = env.step(0)
            assert info["episode_frame_number"] == 4 * (i + 1)
            assert not terminated and truncated == (i == 4499)
            assert reward == 0 and np.array_equal(obs[1:], successor[:3])
            obs = successor
    finally:
        env.close()


class MockALE(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (84, 84), np.uint8)
    action_space = gym.spaces.Discrete(3)
    _frameskip = 1

    def __init__(self, flags=()):
        self.flags = flags
        self.ale = self
        self.t = 0

    def getScreenGrayscale(self):
        return np.full((84, 84), (0, 12, 3, 5, 6)[self.t], np.uint8)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self.getScreenGrayscale(), {"episode_frame_number": 0}

    def step(self, action):
        self.t += 1
        done = self.t in self.flags
        return self.getScreenGrayscale(), 2.0, False, done, {"episode_frame_number": self.t}


@pytest.mark.parametrize(("flags", "pixel", "reward"), [((), 6, 8), ((2,), 12, 4), ((1,), 12, 2)])
def test_pool_only_actual_frames(flags, pixel, reward):
    env = RepeatPool(MockALE(flags))
    env.reset()
    obs, raw, *_ = env.step(1)
    assert np.all(obs == pixel)
    assert raw == reward


class BoundaryEnv(MockALE):
    def __init__(self, kind, reset_marker=0):
        self.kind = kind
        self.reset_marker = reset_marker
        self.resets = 0

    def reset(self, **kwargs):
        self.resets += 1
        self.t = 0
        return np.full(OBS_SHAPE, self.reset_marker + self.resets, np.uint8), {"episode_frame_number": 0}

    def step(self, action):
        self.t = 3
        return (np.full(OBS_SHAPE, 100 + action, np.uint8), 50,
                self.kind == "game_over", self.kind == "cap",
                {"episode_frame_number": 3, "lives": 2})


def test_collector_streams_and_masks():
    envs = iter(BoundaryEnv(k, 10 * j) for j, k in enumerate(("life_loss", "cap", "game_over")))
    c = Collector(lambda: next(envs), [9, 10, 11], 3, lambda env: env.t)
    try:
        a, b, d = c.step([0, 1, 2])
        assert [x.stream for x in (a, b, d)] == [0, 1, 2]
        assert [x.mask_e for x in (a, b, d)] == [1, 0, 0]
        assert [x.mask_i for x in (a, b, d)] == [1, 1, 1]
        assert b.truncated and not b.terminated and d.terminated and not d.truncated
        assert a.next_obs[0, 0, 0] == 100
        assert b.final_obs[0, 0, 0] == 101 and b.next_obs[0, 0, 0] == 12
        assert d.final_obs[0, 0, 0] == 102 and d.next_obs[0, 0, 0] == 22
        assert [x[0, 0, 0] for x in c.obs] == [100, 12, 22]
        assert b.frames == 3 and b.room == 3 and b.reset_room == 0
        assert b.raw_reward == 50 and b.reward == 1
        assert [env.resets for env in c.envs] == [1, 2, 2]
    finally:
        c.close()


def test_external_truncation_rejected():
    c = Collector(lambda: BoundaryEnv("cap"), [42], 8, lambda env: env.t)
    try:
        with pytest.raises(RuntimeError, match="Unexpected truncation"):
            c.step([0])
        assert c.envs[0].resets == 1
    finally:
        c.close()


def test_invalid_actions_do_not_advance_any_stream():
    envs = iter(BoundaryEnv("cap") for _ in range(2))
    c = Collector(lambda: next(envs), [9, 10], 3, lambda env: env.t)
    try:
        for invalid in (-1, 3, 1.9, True):
            with pytest.raises(ValueError, match="Invalid collector action"):
                c.step([0, invalid])
            assert [env.t for env in c.envs] == [0, 0] and c.cursor == 0
        assert [x.action for x in c.step([np.int64(1), 2])] == [1, 2]
    finally:
        c.close()


def test_partial_emulator_failure_cannot_be_retried_on_same_collector():
    envs = iter([BoundaryEnv("life_loss"), BoundaryEnv("cap")])
    c = Collector(lambda: next(envs), [9, 10], 8, lambda env: env.t)
    try:
        with pytest.raises(RuntimeError, match="Unexpected truncation"):
            c.step([0, 1])
        assert c.envs[0].t == 3
        with pytest.raises(RuntimeError, match="previous partial batch"):
            c.step([0])
    finally:
        c.close()


def test_partial_calls_round_robin_without_counting_resets():
    envs = iter(BoundaryEnv("cap") for _ in range(3))
    c = Collector(lambda: next(envs), [9, 10, 11], 3, lambda env: env.t)
    try:
        assert c.active(2) == [0, 1]
        assert [x.stream for x in c.step([0, 1])] == [0, 1]
        assert c.active(2) == [2, 0]
        assert [x.stream for x in c.step([2, 0])] == [2, 0]
        assert [env.resets for env in c.envs] == [3, 2, 2]
    finally:
        c.close()
