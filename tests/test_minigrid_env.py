"""Tests for minigrid_env.py (stage 1) plus passive noise and intermediate rewards. Run with: uv run pytest -q

They cover the frame pipeline, the fixed layout, the goal reward, the episode limit, sticky
actions, same-step autoreset in the vector env, the env-flag check in ppo_rnd.py, passive
observation noise, and intermediate rewards.
"""

import copy
from collections import deque

import cv2
import gymnasium as gym
import numpy as np
import pytest
from minigrid.core.actions import Actions
from minigrid.core.constants import COLORS

from minigrid_env import (
    EpisodeStats,
    FixedLayout,
    GoalReward,
    MiniGridConfig,
    StickyAction,
    is_minigrid_env,
    make_config,
    make_env,
    make_vector_env,
    room_map,
)
from ppo_rnd import Args, check_env_flags, finished_games

DOORKEY = "MiniGrid-DoorKey-8x8-v0"
DOORKEY_LIMIT = 640  # MiniGrid's default for DoorKey: 10 * size**2
NO_STICKY = MiniGridConfig(sticky_prob=0.0)


def shortest_actions(env) -> list[int]:
    """Shortest action sequence from the env's current state to the goal (breadth-first search).

    Tries every useful action from every reachable state, on copies of the MiniGrid env, so the
    first path that reaches the goal is a shortest one.
    """

    def state_key(e):
        carrying = e.carrying.type if e.carrying else None
        return e.grid.encode().tobytes(), tuple(int(x) for x in e.agent_pos), e.agent_dir, carrying

    start = env.unwrapped
    moves = [Actions.left, Actions.right, Actions.forward, Actions.pickup, Actions.toggle]
    queue = deque([(copy.deepcopy(start), [])])
    seen = {state_key(start)}
    while queue:
        state, path = queue.popleft()
        for action in moves:
            nxt = copy.deepcopy(state)
            _, reward, terminated, _, _ = nxt.step(action)
            if terminated and reward > 0:
                return path + [int(action)]
            if not terminated and state_key(nxt) not in seen:
                seen.add(state_key(nxt))
                queue.append((nxt, path + [int(action)]))
    raise AssertionError("goal not reachable")


def gray(rgb) -> int:
    """Grayscale value of one RGB colour, with the same conversion as the frames."""
    return int(cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2GRAY)[0, 0])


# ---------------------------------------------------------------- frames
def test_obs_shape_dtype_and_zero_padding():
    env = make_env(DOORKEY, NO_STICKY)
    obs, _ = env.reset(seed=0)
    assert env.observation_space == gym.spaces.Box(0, 255, (4, 84, 84), np.uint8)
    assert obs.shape == (4, 84, 84) and obs.dtype == np.uint8
    assert not obs[:3].any() and obs[3].any()  # 3 black frames, then the first real frame
    obs2, *_ = env.step(Actions.right)
    assert np.array_equal(obs2[:3], obs[1:])  # the stack moves by one frame per step


def test_frame_is_grayscale_resize_of_full_map():
    env = make_env(DOORKEY, NO_STICKY)
    obs, _ = env.reset(seed=0)
    rgb = env.unwrapped.get_frame(highlight=False, tile_size=21)
    expected = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (84, 84), interpolation=cv2.INTER_AREA)
    assert np.array_equal(obs[3], expected)


def test_layout_identical_across_resets_and_envs():
    env = make_env(DOORKEY, NO_STICKY)
    first = [env.reset(seed=s)[0][3] for s in range(5)]
    assert all(np.array_equal(first[0], f) for f in first)
    envs = make_vector_env(DOORKEY, 4, seed=1, config=NO_STICKY, vector_mode="sync")
    try:
        obs, _ = envs.reset(seed=1)
        assert all(np.array_equal(obs[i, 3], first[0]) for i in range(4))
    finally:
        envs.close()


def test_doorkey_object_types_differ_in_grayscale():
    # DoorKey colours: floor black, wall grey, agent red, key and door yellow, goal green.
    levels = {"floor": 0, "wall": gray(COLORS["grey"]), "agent": gray(COLORS["red"]),
              "key/door": gray(COLORS["yellow"]), "goal": gray(COLORS["green"])}
    values = sorted(levels.values())
    assert min(b - a for a, b in zip(values, values[1:])) >= 20, levels


# ---------------------------------------------------------------- reward and episode limit
def test_reward_one_only_at_goal():
    env = make_env(DOORKEY, NO_STICKY)
    env.reset(seed=0)
    path = shortest_actions(env)
    for t, action in enumerate(path, start=1):
        _, reward, terminated, truncated, info = env.step(action)
        at_end = t == len(path)
        assert (reward, terminated, truncated) == ((1.0, True, False) if at_end else (0.0, False, False))
    assert info["episode"] == {"r": 1.0, "l": len(path), "success": 1, "cells": 10, "furthest_room": 2}
    # cells: the start cell + one new cell per "forward" in the 17-action path (9 of them)
    assert 0 < info["minigrid_reward"] < 1  # MiniGrid's own reward is step-discounted


def test_truncation_at_doorkey_limit():
    env = make_env(DOORKEY, NO_STICKY)
    env.reset(seed=0)
    for t in range(1, DOORKEY_LIMIT + 1):
        _, reward, terminated, truncated, info = env.step(Actions.left)  # turning never ends an episode
        assert reward == 0.0 and not terminated
        assert truncated == (t == DOORKEY_LIMIT)
    assert info["episode"] == {"r": 0.0, "l": DOORKEY_LIMIT, "success": 0, "cells": 1, "furthest_room": 1}


class RewardEveryStep(gym.Wrapper):
    """Test helper: adds a reward of 0.5 to every step, so the return is positive without the goal."""

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward + 0.5, terminated, truncated, info


def test_success_means_terminated_on_goal_not_positive_return():
    env = EpisodeStats(RewardEveryStep(GoalReward(FixedLayout(gym.make(DOORKEY)))))
    env.reset(seed=0)
    for _ in range(DOORKEY_LIMIT):  # positive return, goal never reached
        _, _, terminated, truncated, info = env.step(Actions.left)
    assert truncated and not terminated
    assert info["episode"]["r"] > 0 and info["episode"]["success"] == 0
    env.reset(seed=0)
    for action in shortest_actions(env):
        _, _, terminated, _, info = env.step(action)
    assert terminated and info["episode"]["success"] == 1


def test_room_map_doorkey():
    env = make_env(DOORKEY, NO_STICKY)
    env.reset(seed=0)
    expected = np.array([  # rows = y, as on screen; 0 = wall, door at (5, 2) belongs to room 1
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 0, 2, 0],
        [0, 1, 1, 1, 1, 1, 2, 0],
        [0, 1, 1, 1, 1, 0, 2, 0],
        [0, 1, 1, 1, 1, 0, 2, 0],
        [0, 1, 1, 1, 1, 0, 2, 0],
        [0, 1, 1, 1, 1, 0, 2, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
    ])
    assert np.array_equal(room_map(env.unwrapped.grid).T, expected)


def test_agent_pos_in_info_and_distinct_cells():
    env = make_env(DOORKEY, NO_STICKY)
    _, info = env.reset(seed=0)
    assert tuple(info["agent_pos"]) == (3, 4)  # start cell, facing down
    positions = [tuple(env.step(Actions.forward)[4]["agent_pos"]) for _ in range(3)]
    assert positions == [(3, 5), (3, 6), (3, 6)]  # the third step bumps into the wall
    for _ in range(DOORKEY_LIMIT - 3):
        _, _, _, truncated, info = env.step(Actions.left)
    assert truncated and info["episode"]["cells"] == 3


# ---------------------------------------------------------------- sticky actions
def test_sticky_repeat_rate_matches_probability():
    # Only the wrappers that matter here (no rendering), so that many steps run fast.
    env = StickyAction(FixedLayout(gym.make(DOORKEY)), prob=0.25)
    env.reset(seed=3)
    rng = np.random.default_rng(0)
    repeats, steps = 0, 10_000
    for _ in range(steps):
        _, _, terminated, truncated, info = env.step(int(rng.integers(7)))
        repeats += info["sticky_repeat"]
        if terminated or truncated:
            env.reset()
    assert abs(repeats / steps - 0.25) < 0.02  # ~4.6 standard deviations


def test_sticky_never_repeats_on_first_step():
    env = make_env(DOORKEY, make_config(DOORKEY, sticky_prob=1.0))  # p=1: every later step repeats
    for _ in range(2):  # also after a second reset
        env.reset(seed=0)
        start_dir = env.unwrapped.agent_dir
        flags = [env.step(a)[4]["sticky_repeat"] for a in (Actions.right, Actions.left, Actions.left)]
        assert flags == [False, True, True]
        assert env.unwrapped.agent_dir == (start_dir + 3) % 4  # executed: right, right, right


def test_sticky_zero_is_deterministic():
    envs = [make_env(DOORKEY, NO_STICKY) for _ in range(2)]
    for env, seed in zip(envs, (1, 2)):
        env.reset(seed=seed)
    rng = np.random.default_rng(0)
    for _ in range(300):
        action = int(rng.integers(7))
        out = [env.step(action) for env in envs]
        assert np.array_equal(out[0][0], out[1][0])  # different seeds, same frames
        assert not out[0][4]["sticky_repeat"] and not out[1][4]["sticky_repeat"]


def test_sticky_pattern_depends_only_on_seed():
    def pattern(seed):
        env = make_env(DOORKEY, make_config(DOORKEY, sticky_prob=0.25))
        env.reset(seed=seed)
        return [env.step(Actions.left)[4]["sticky_repeat"] for _ in range(200)]

    assert pattern(1) == pattern(1)
    assert pattern(1) != pattern(2)


def test_sticky_prob_must_be_a_probability():
    with pytest.raises(ValueError):
        make_env(DOORKEY, make_config(DOORKEY, sticky_prob=1.5))


# ---------------------------------------------------------------- vector env
@pytest.mark.parametrize("vector_mode", ["sync", "async"])
def test_vector_env_same_step_autoreset(vector_mode):
    envs = make_vector_env(DOORKEY, 2, seed=1, config=NO_STICKY, vector_mode=vector_mode)
    try:
        obs, _ = envs.reset(seed=1)
        for _ in range(DOORKEY_LIMIT):
            prev = obs
            obs, reward, terminated, truncated, infos = envs.step(np.full(2, int(Actions.left)))
        assert truncated.all() and not terminated.any()
        finished = [(int(i), ep) for i, ep in finished_games(infos)]
        assert finished == [(0, {"r": 0.0, "l": DOORKEY_LIMIT}), (1, {"r": 0.0, "l": DOORKEY_LIMIT})]
        for i in range(2):
            assert np.array_equal(infos["final_obs"][i][:3], prev[i][1:])  # last stack of the old episode
            assert not obs[i][:3].any() and obs[i][3].any()  # first stack of the new episode
        # agent_pos of the finished episode's last step is in final_info, the new start at the top
        assert infos["final_info"]["agent_pos"].shape == (2, 2)
        assert infos["agent_pos"].tolist() == [[3, 4], [3, 4]]
    finally:
        envs.close()


# ---------------------------------------------------------------- config and flags in ppo_rnd.py
def test_make_config_ignores_none():
    assert make_config(DOORKEY, sticky_prob=None) == MiniGridConfig()
    assert make_config(DOORKEY, sticky_prob=0.1).sticky_prob == 0.1


def test_env_id_routing():
    assert is_minigrid_env(DOORKEY) and is_minigrid_env("RoomChain-v0")
    assert not is_minigrid_env("MontezumaRevenge-v5") and not is_minigrid_env("Breakout-v5")


@pytest.mark.parametrize("env_id, flags", [
    (DOORKEY, {"noop_max": 5}),
    (DOORKEY, {"max_episode_steps": 200}),
    (DOORKEY, {"env_preset": "cleanrl"}),
    ("Breakout-v5", {"mg_sticky_prob": 0.1}),
    ("Breakout-v5", {"mg_bonus_window": 5}),
    ("Breakout-v5", {"mg_num_rooms": 3}),
    (DOORKEY, {"mg_num_rooms": 3}),  # RoomChain-only flags are refused for other MiniGrid envs
    (DOORKEY, {"mg_steps_per_room": 10}),
    (DOORKEY, {"mg_room_tiles": 4}),
    (DOORKEY, {"mg_room_max_shared": 1}),
    ("RoomChain-v0", {"noop_max": 5}),
])
def test_flag_of_other_env_family_stops_the_run(env_id, flags):
    with pytest.raises(SystemExit):
        check_env_flags(Args(env_id=env_id, **flags), is_minigrid_env(env_id))


@pytest.mark.parametrize("env_id, flags", [
    (DOORKEY, {}),
    (DOORKEY, {"mg_sticky_prob": 0.1}),
    (DOORKEY, {"mg_bonus_window": 5}),
    ("RoomChain-v0", {"mg_sticky_prob": 0.0, "mg_num_rooms": 3, "mg_steps_per_room": 10,
                      "mg_room_tiles": 4, "mg_room_max_shared": 1}),
    ("Breakout-v5", {"noop_max": 5}),
    ("Breakout-v5", {}),
])
def test_matching_flags_are_accepted(env_id, flags):
    check_env_flags(Args(env_id=env_id, **flags), is_minigrid_env(env_id))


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


def test_episode_stats_includes_success_and_cells():
    env = make_env("MiniGrid-DoorKey-5x5-v0", MiniGridConfig(sticky_prob=0.0), seed=0)
    try:
        env.reset()
        info = {}
        for _ in range(env.unwrapped.max_steps):
            _, _, term, trunc, info = env.step(0)  # turn left in place
            if term or trunc:
                break
        assert "episode" in info
        assert info["episode"]["success"] == 0
        assert info["episode"]["cells"] == 1
    finally:
        env.close()
