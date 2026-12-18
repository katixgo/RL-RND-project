"""Tests for atari_env.py. Run with: uv run pytest -q

They cover every switch that differs between the `paper` and `cleanrl` presets
(episode end, step cap, noop start, fire reset, frame-stack padding), plus pixel
processing, unclipped scores, room tracking and same-step autoreset in the vector env.
"""

import cv2
import numpy as np
import pytest
from ale_py import Action

from atari_env import PRESETS, AtariEnv, game_from_env_id, make_config, make_vector_env


class RecordingALE:
    """Wraps an ALEInterface and records every action passed to act()."""

    def __init__(self, ale):
        self._ale = ale
        self.actions = []

    def act(self, action, *args):
        self.actions.append(action)
        return self._ale.act(action, *args)

    def __getattr__(self, name):
        return getattr(self._ale, name)


def make_env(game="breakout", preset="cleanrl", seed=0, **overrides):
    return AtariEnv(game, make_config(preset, **overrides), seed=seed)


def play_until_done(env, rng, max_steps=20_000):
    """Random actions until terminated/truncated; returns (obs, rew, term, trunc, info, steps, history)."""
    history = []
    for t in range(max_steps):
        out = env.step(rng.integers(env.action_space.n))
        history.append(out)
        if out[2] or out[3]:
            return (*out, t + 1, history)
    raise AssertionError("episode did not end")


# ---------------------------------------------------------------- presets / ids
def test_preset_values():
    paper, cleanrl = PRESETS["paper"], PRESETS["cleanrl"]
    assert (paper.episodic_life, paper.max_episode_steps, paper.noop_max, paper.fire_reset, paper.stack_padding) == (
        False, 4500, 0, False, "zeros")
    assert (cleanrl.episodic_life, cleanrl.max_episode_steps, cleanrl.noop_max, cleanrl.fire_reset,
            cleanrl.stack_padding) == (True, 108000, 30, True, "first_frame")
    for cfg in (paper, cleanrl):  # shared settings
        assert (cfg.frame_skip, cfg.stack_num, cfg.img_size, cfg.repeat_action_probability,
                cfg.full_action_space) == (4, 4, 84, 0.25, False)


def test_overrides_and_env_ids():
    cfg = make_config("paper", noop_max=30, fire_reset=None)
    assert cfg.noop_max == 30 and cfg.fire_reset is False
    assert game_from_env_id("MontezumaRevenge-v5") == "montezuma_revenge"
    assert game_from_env_id("ALE/MsPacman-v5") == "ms_pacman"
    assert game_from_env_id("PitfallNoFrameskip-v4") == "pitfall"
    assert game_from_env_id("breakout") == "breakout"
    with pytest.raises(ValueError):
        game_from_env_id("NotAGame-v5")


# ---------------------------------------------------------------- noop start + fire reset
def test_reset_actions_cleanrl_noop_then_fire():
    noop_counts = set()
    for seed in range(20):
        env = make_env(preset="cleanrl")
        env.ale = RecordingALE(env.ale)
        env.reset(seed=seed)
        actions = env.ale.actions
        # envpool: (1..30 random) - 1 NOOPs, then FIRE
        assert actions[-1] == Action.FIRE
        assert all(a == Action.NOOP for a in actions[:-1])
        assert 0 <= len(actions) - 1 <= 29
        noop_counts.add(len(actions) - 1)
    assert len(noop_counts) > 5  # the number of noops is random


def test_reset_actions_paper_none():
    env = make_env(preset="paper")
    env.ale = RecordingALE(env.ale)
    env.reset(seed=0)
    assert env.ale.actions == []


def test_fire_reset_only_if_game_has_fire():
    env = make_env(game="pong", preset="cleanrl", noop_max=0)  # Pong has FIRE in its minimal set
    env.ale = RecordingALE(env.ale)
    env.reset(seed=0)
    assert env.ale.actions == [Action.FIRE]


# ---------------------------------------------------------------- frame stack
def test_obs_is_ale_grayscale_resized_inter_area():
    env = make_env(preset="paper")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (4, 84, 84) and obs.dtype == np.uint8
    screen = env.ale.getScreenGrayscale()
    np.testing.assert_array_equal(obs[-1], cv2.resize(screen, (84, 84), interpolation=cv2.INTER_AREA))


def test_stack_padding_after_game_reset():
    obs, _ = make_env(preset="paper").reset(seed=0)
    assert not obs[:3].any() and obs[3].any()  # zero padded
    obs, _ = make_env(preset="cleanrl").reset(seed=0)
    for i in range(3):
        np.testing.assert_array_equal(obs[i], obs[3])  # first frame repeated
    # each step shifts the stack by one frame
    env = make_env(preset="paper")
    obs0, _ = env.reset(seed=0)
    obs1, *_ = env.step(0)
    np.testing.assert_array_equal(obs1[:3], obs0[1:])


# ---------------------------------------------------------------- episode end
def test_paper_episode_ends_only_at_game_over():
    env = make_env(preset="paper")
    _, info = env.reset(seed=1)
    start_lives = info["lives"]
    obs, rew, term, trunc, info, steps, history = play_until_done(env, np.random.default_rng(0))
    assert term and not trunc and info["game_over"] and info["lives"] == 0
    lives_seen = [h[4]["lives"] for h in history]
    assert max(lives_seen) == start_lives and min(lives_seen) == 0  # lives were lost without ending it
    assert not any(h[2] or h[3] for h in history[:-1])
    # full-game unclipped return; clipped rewards are signs
    raw = [h[4]["raw_reward"] for h in history]
    assert info["episode"]["r"] == pytest.approx(sum(raw)) and info["episode"]["l"] == steps
    assert all(h[1] == np.sign(h[4]["raw_reward"]) for h in history)


def test_reward_clipped_and_raw_reward_unclipped():
    env = make_env(game="space_invaders", preset="paper")  # aliens are worth 5-30 points
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    raw, clipped = [], []
    for _ in range(500):
        _, rew, *_, info = env.step(rng.integers(env.action_space.n))
        raw.append(info["raw_reward"])
        clipped.append(rew)
    assert max(raw) > 1 and set(clipped) <= {0.0, 1.0} and max(clipped) == 1.0


def test_cleanrl_life_loss_ends_episode_but_not_game():
    env = make_env(preset="cleanrl")
    _, info = env.reset(seed=1)
    start_lives = info["lives"]
    rng = np.random.default_rng(0)
    final_obs, _, term, trunc, info, *_ = play_until_done(env, rng)
    assert term and not trunc and not info["game_over"]
    assert info["lives"] == start_lives - 1 and "episode" not in info  # no full-game stats yet
    elapsed = env._elapsed
    env.ale = RecordingALE(env.ale)
    obs, info = env.reset()  # autoreset after a life loss: the game continues
    assert info["lives"] == start_lives - 1
    assert env._elapsed == elapsed  # step counter for the cap is not reset (envpool)
    assert env.ale.actions[-1] == Action.FIRE  # noop + fire are applied again
    np.testing.assert_array_equal(obs[:3], final_obs[1:])  # stack is NOT refilled (push_all=false)
    # play on: the full-game stats arrive at game over, after several life-loss episodes
    episodes = 1
    while True:
        _, _, term, trunc, info, *_ = play_until_done(env, rng)
        episodes += 1
        if info["game_over"]:
            break
        env.reset()
    assert episodes == start_lives and "episode" in info and info["lives"] == 0
    obs, info = env.reset()  # after game over: full reset
    assert info["lives"] == start_lives and env._elapsed == 0


# ---------------------------------------------------------------- step cap
@pytest.mark.parametrize("preset", ["paper", "cleanrl"])
def test_step_cap(preset):
    env = make_env(preset=preset, max_episode_steps=7)
    env.reset(seed=0)
    for t in range(7):
        obs, _, term, trunc, info = env.step(0)
        assert (term, trunc) == (False, t == 6)
    assert info["episode"]["l"] == 7 and not info["game_over"]
    obs, _ = env.reset()  # the cap forces a full game reset in both presets
    assert env._elapsed == 0
    if preset == "cleanrl":
        assert all((obs[i] == obs[3]).all() for i in range(3))
    else:
        assert not obs[:3].any()


# ---------------------------------------------------------------- rooms
def test_room_tracking_montezuma():
    env = make_env(game="montezuma_revenge", preset="paper", max_episode_steps=10)
    env.reset(seed=0)
    for _ in range(10):
        *_, info = env.step(0)
    assert info["episode"]["rooms"] == (1,) and info["episode"]["n_rooms"] == 1  # starting room
    env = make_env(game="breakout", preset="paper", max_episode_steps=1)
    env.reset(seed=0)
    *_, info = env.step(0)
    assert "rooms" not in info["episode"]


# ---------------------------------------------------------------- vector env
@pytest.mark.parametrize("vector_mode", ["sync", "async"])
def test_vector_env_same_step_autoreset(vector_mode):
    envs = make_vector_env("Breakout-v5", 2, seed=1, config=make_config("cleanrl", max_episode_steps=3),
                           vector_mode=vector_mode)
    try:
        obs, _ = envs.reset(seed=1)
        assert obs.shape == (2, 4, 84, 84) and obs.dtype == np.uint8
        for _ in range(2):
            obs, rew, term, trunc, infos = envs.step(np.zeros(2, dtype=np.int64))
            assert not (term | trunc).any() and "final_obs" not in infos
        last = obs
        obs, rew, term, trunc, infos = envs.step(np.zeros(2, dtype=np.int64))
        assert trunc.all() and not term.any()
        # same step: obs is already the first frame of the new episode (stack filled with it) ...
        for i in range(2):
            assert all((obs[i, k] == obs[i, 3]).all() for k in range(3))
            # ... and the real last observation is in final_obs
            np.testing.assert_array_equal(infos["final_obs"][i][:3], last[i][1:])
        final = infos["final_info"]
        assert final["_episode"].all() and (final["episode"]["l"] == 3).all()
        assert "lives" in infos and "raw_reward" in infos
    finally:
        envs.close()
