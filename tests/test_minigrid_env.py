"""Tests for minigrid_env.py passive noise, intermediate rewards, and episode stats."""

import numpy as np
import pytest

from minigrid_env import MiniGridConfig, make_env


def test_pixel_obs_shape_and_noise_modes():
    clean_env = make_env("MiniGrid-DoorKey-5x5-v0", MiniGridConfig(sticky_prob=0.0, noise_type="none"), seed=0)
    white_env = make_env(
        "MiniGrid-DoorKey-5x5-v0", MiniGridConfig(sticky_prob=0.0, noise_type="white", noise_prob=0.2), seed=0
    )
    static_env = make_env(
        "MiniGrid-DoorKey-5x5-v0", MiniGridConfig(sticky_prob=0.0, noise_type="static", noise_prob=0.2), seed=0
    )
    patch_env = make_env(
        "MiniGrid-DoorKey-5x5-v0", MiniGridConfig(sticky_prob=0.0, noise_type="patch", patch_size=16), seed=0
    )
    try:
        clean_obs, _ = clean_env.reset()
        white_obs, _ = white_env.reset()
        static_obs, _ = static_env.reset()
        patch_obs, _ = patch_env.reset()

        for obs in (clean_obs, white_obs, static_obs, patch_obs):
            assert obs.shape == (4, 84, 84)
            assert obs.dtype == np.uint8

        # White noise only flips corrupted pixels to 255
        diff_white = white_obs[3] != clean_obs[3]
        assert diff_white.any()
        assert (white_obs[3][diff_white] == 255).all()

        # Static noise corrupts pixels across [0, 255]
        assert (static_obs[3] != clean_obs[3]).any()

        # Patch noise only modifies the top-left 16x16 corner
        assert (patch_obs[3, :16, :16] != clean_obs[3, :16, :16]).any()
        np.testing.assert_array_equal(patch_obs[3, 16:, :], clean_obs[3, 16:, :])
        np.testing.assert_array_equal(patch_obs[3, :, 16:], clean_obs[3, :, 16:])
    finally:
        for e in (clean_env, white_env, static_env, patch_env):
            e.close()


def test_intermediate_reward_key_only_once():
    env = make_env(
        "MiniGrid-DoorKey-5x5-v0",
        MiniGridConfig(sticky_prob=0.0, intermediate_rewards=True),
        seed=0,
    )
    try:
        env.reset()
        base = env.unwrapped
        # Place agent directly facing the key so action 3 (pickup) grabs it, then 4 (drop), then 3 (pickup)
        key_pos = None
        for x in range(base.width):
            for y in range(base.height):
                obj = base.grid.get(x, y)
                if obj is not None and obj.type == "key":
                    key_pos = (x, y)
                    break
            if key_pos is not None:
                break
        assert key_pos is not None

        # Find an empty neighbor of key_pos and face the key
        dirs = [(1, 0, 0), (0, 1, 1), (-1, 0, 2), (0, -1, 3)]
        for dx, dy, dir_idx in dirs:
            nx, ny = key_pos[0] - dx, key_pos[1] - dy
            if 0 <= nx < base.width and 0 <= ny < base.height and base.grid.get(nx, ny) is None:
                base.agent_pos = np.array([nx, ny])
                base.agent_dir = dir_idx
                break

        _, r_pick1, _, _, _ = env.step(3)  # pickup
        _, r_drop, _, _, _ = env.step(4)   # drop
        _, r_pick2, _, _, _ = env.step(3)  # pickup again
        assert r_pick1 == pytest.approx(0.5)
        assert r_drop == pytest.approx(0.0)
        assert r_pick2 == pytest.approx(0.0)
    finally:
        env.close()


def test_episode_stats_includes_success_and_unique_tiles():
    env = make_env("MiniGrid-DoorKey-5x5-v0", MiniGridConfig(sticky_prob=0.0), seed=0)
    try:
        env.reset()
        info = {}
        for _ in range(env.unwrapped.max_steps):
            _, _, term, trunc, info = env.step(0)  # turn left in place
            if term or trunc:
                break
        assert "episode" in info
        assert info["episode"]["success"] == 0.0
        assert info["episode"]["unique_tiles"] == 1
    finally:
        env.close()
