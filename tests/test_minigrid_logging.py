"""Tests for minigrid_logging.py. Run with: uv run pytest -q

They cover the pairing of intrinsic rewards with cells, the Spearman correlation, the
statistics the logger collects, and (one short training run) the wiring into ppo_rnd.py,
including checkpoints and resuming.
"""

import numpy as np
import pytest
from minigrid.core.actions import Actions

from minigrid_env import MiniGridConfig, make_env, make_vector_env
from minigrid_logging import MiniGridLogger, average_ranks, log_log_slope, scored_positions, spearman
from rnd import last_frames_for_rnd
from test_minigrid_env import DOORKEY, DOORKEY_LIMIT, shortest_actions

NO_STICKY = MiniGridConfig(sticky_prob=0.0)


class FakeWriter:
    """Records add_scalar calls instead of writing TensorBoard files."""

    def __init__(self):
        self.scalars = []

    def add_scalar(self, tag, value, step):
        self.scalars.append((tag, float(value), step))

    def values(self, tag):
        return [v for t, v, _ in self.scalars if t == tag]


# ---------------------------------------------------------------- pairing reward <-> cell
def test_scored_position_belongs_to_the_frame_rnd_scores():
    """At every step, also at episode ends, the position is that of the frame RND scores.

    Two single envs get the same actions as the vector env. They are not reset automatically,
    so after each step their frame and position are the real next observation.
    """
    envs = make_vector_env(DOORKEY, 2, seed=1, config=NO_STICKY, vector_mode="sync")
    singles = [make_env(DOORKEY, NO_STICKY) for _ in range(2)]
    try:
        envs.reset(seed=1)
        for env in singles:
            env.reset(seed=1)
        script = shortest_actions(singles[0])  # env 0 reaches the goal early, env 1 runs to the limit
        rng = np.random.default_rng(0)
        episode_ends = 0
        for t in range(DOORKEY_LIMIT + 20):
            actions = rng.integers(7, size=2)
            if t < len(script):
                actions[0] = script[t]
            next_obs, _, _, _, infos = envs.step(actions)
            frames = last_frames_for_rnd(next_obs, infos)
            positions = scored_positions(infos)
            for i, env in enumerate(singles):
                obs, _, terminated, truncated, info = env.step(int(actions[i]))
                assert np.array_equal(frames[i], obs[3])
                assert tuple(positions[i]) == tuple(info["agent_pos"])
                if terminated or truncated:
                    episode_ends += 1
                    env.reset(seed=1)
        assert episode_ends >= 3  # env 0 at the goal (and later at the limit), env 1 at the limit
    finally:
        envs.close()


# ---------------------------------------------------------------- Spearman
def test_average_ranks_with_ties():
    assert average_ranks(np.array([10.0, 30.0, 20.0])).tolist() == [1, 3, 2]
    assert average_ranks(np.array([5.0, 1.0, 5.0, 3.0])).tolist() == [3.5, 1, 3.5, 2]


def test_spearman_known_values():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert spearman(a, a**3) == pytest.approx(1.0)  # any increasing function: +1
    assert spearman(a, -a) == pytest.approx(-1.0)
    # by hand: ranks (1, 2.5, 2.5, 4) and (1, 2, 3, 4), both with mean 2.5;
    # covariance 1.125, variances 1.125 and 1.25 -> correlation 1.125 / sqrt(1.125 * 1.25) = sqrt(0.9)
    ties = spearman(np.array([1.0, 2.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0, 4.0]))
    assert ties == pytest.approx(np.sqrt(0.9))
    assert np.isnan(spearman(np.array([1.0, 2.0]), np.array([2.0, 1.0])))  # too few values
    assert np.isnan(spearman(a, np.ones(5)))  # constant


# ---------------------------------------------------------------- the logger
def fake_infos(agent_pos, final=None):
    """infos as the vector env returns them; final: {env index: (last cell, episode dict)}."""
    infos = {"agent_pos": np.array(agent_pos), "_agent_pos": np.ones(len(agent_pos), bool)}
    if final:
        n = len(agent_pos)
        done = np.array([i in final for i in range(n)])
        last = np.array([final[i][0] if i in final else (0, 0) for i in range(n)])
        keys = ("r", "l", "success", "cells", "furthest_room")
        episode = {k: np.array([final[i][1][k] if i in final else 0 for i in range(n)]) for k in keys}
        infos["final_obs"] = np.empty(n, dtype=object)
        infos["_final_obs"] = done
        infos["final_info"] = {"agent_pos": last, "_agent_pos": done, "episode": episode, "_episode": done}
    return infos


def test_logger_counts_visits_and_rewards_per_cell():
    log = MiniGridLogger(DOORKEY, NO_STICKY)
    assert log.reachable.sum() == 4 * 6 + 1 + 6  # left room, door, right room (key and goal included)
    writer = FakeWriter()
    log.on_step(fake_infos([(1, 1), (1, 1)]), np.array([2.0, 4.0]), writer, 2)
    log.on_step(fake_infos([(1, 1), (6, 6)]), np.array([6.0, 1.0]), writer, 4)
    assert log.visits[1, 1] == 3 and log.visits[6, 6] == 1  # two envs on one cell count twice
    assert log.mean_int_reward()[1, 1] == pytest.approx(4.0) and log.mean_int_reward()[6, 6] == 1.0
    assert np.isnan(log.mean_int_reward()[2, 2])  # never visited
    assert log.visited_share() == pytest.approx(2 / 31)
    assert log.rooms_visited == {1, 2}


def test_logger_uses_final_cell_and_writes_episode_stats():
    log = MiniGridLogger(DOORKEY, NO_STICKY)
    writer = FakeWriter()
    episode = {"r": 1.0, "l": 17, "success": 1, "cells": 10, "furthest_room": 2}
    # env 0 reached the goal (6, 6) in this step; agent_pos already shows the new start (3, 4)
    log.on_step(fake_infos([(3, 4), (2, 2)], final={0: ((6, 6), episode)}), np.array([5.0, 1.0]), writer, 100)
    assert log.visits[6, 6] == 1 and log.visits[3, 4] == 0
    assert writer.values("minigrid/episode_success") == [1.0]
    assert writer.values("minigrid/episode_cells") == [10.0]
    assert writer.values("minigrid/episode_furthest_room") == [2.0]
    assert log.first_success_step == 100
    log.on_step(fake_infos([(3, 4), (2, 2)], final={0: ((6, 6), episode)}), np.array([5.0, 1.0]), writer, 200)
    assert log.first_success_step == 100  # only the first one counts
    assert writer.values("minigrid/first_success_step") == [100.0]


def test_logger_correlation_and_state_round_trip(tmp_path):
    log = MiniGridLogger(DOORKEY, NO_STICKY)
    writer = FakeWriter()
    # bonus exactly 1/sqrt(n) at the time of each visit: rarely visited cells have a higher mean
    for cell, n in (((1, 1), 1), ((2, 2), 4), ((3, 3), 9), ((4, 4), 16)):
        for k in range(1, n + 1):
            log.on_step(fake_infos([cell]), np.array([1 / np.sqrt(k)]), writer, k)
    assert log.bonus_count_correlation() == pytest.approx(1.0)
    log.log_iteration(writer, 50)
    assert writer.values("minigrid/bonus_count_spearman") == [pytest.approx(1.0)]
    assert writer.values("minigrid/rooms_visited") == [1.0]

    copy = MiniGridLogger(DOORKEY, NO_STICKY)
    copy.load_state(log.state())
    assert np.array_equal(copy.visits, log.visits) and copy.rooms_visited == log.rooms_visited

    log.save_arrays(str(tmp_path), update=7)
    saved = np.load(tmp_path / "minigrid_cells_000007.npz")
    assert np.array_equal(saved["visits"], log.visits)
    assert np.array_equal(saved["mean_int_reward"], log.mean_int_reward(), equal_nan=True)


def test_visit_counts_sum_to_agent_steps():
    """Every agent step is counted exactly once, also across episode ends (goal and step limit)."""
    envs = make_vector_env(DOORKEY, 2, seed=1, config=NO_STICKY, vector_mode="sync")
    log = MiniGridLogger(DOORKEY, NO_STICKY, bonus_window=3)
    writer = FakeWriter()
    start = make_env(DOORKEY, NO_STICKY)
    start.reset(seed=1)
    script = shortest_actions(start)  # env 0 follows it and reaches the goal early
    try:
        envs.reset(seed=1)
        rng = np.random.default_rng(0)
        steps, iteration_length = DOORKEY_LIMIT + 60, 128
        for t in range(steps):
            actions = rng.integers(7, size=2)
            if t < len(script):
                actions[0] = script[t]
            _, _, _, _, infos = envs.step(actions)
            log.on_step(infos, rng.random(2), writer, 2 * (t + 1))
            if (t + 1) % iteration_length == 0:
                log.log_iteration(writer, 2 * (t + 1))
    finally:
        envs.close()
    assert writer.values("minigrid/episode_success") == [1.0, 0.0, 0.0]  # goal, then 2x step limit
    assert log.visits.sum() == 2 * steps
    assert log.window_visits().sum() == 2 * 3 * iteration_length  # the last 3 finished iterations
    assert log.iter_visits.sum() == 2 * (steps % iteration_length)  # the unfinished iteration


def test_window_uses_only_the_last_k_iterations():
    log = MiniGridLogger(DOORKEY, NO_STICKY, bonus_window=2)
    writer = FakeWriter()
    for rewards in ([100.0, 100.0, 100.0], [10.0], [20.0]):  # three iterations on cell (1, 1)
        for r in rewards:
            log.on_step(fake_infos([(1, 1)]), np.array([r]), writer, 0)
        log.log_iteration(writer, 0)
    assert log.visits[1, 1] == 5 and log.mean_int_reward()[1, 1] == pytest.approx(330 / 5)
    assert log.window_visits()[1, 1] == 2  # only iterations 2 and 3
    assert log.window_mean_int_reward()[1, 1] == pytest.approx(15.0)


def test_window_statistics_of_a_count_based_bonus():
    """A bonus of exactly 1/sqrt(n): Spearman +1 (fewer visits, higher bonus) and slope -0.5."""
    log = MiniGridLogger(DOORKEY, NO_STICKY)
    writer = FakeWriter()
    for cell, n in (((1, 1), 1), ((2, 2), 4), ((3, 3), 9), ((4, 4), 16)):
        for _ in range(n):
            log.on_step(fake_infos([cell]), np.array([1 / np.sqrt(n)]), writer, 0)
    log.log_iteration(writer, 10)
    assert writer.values("minigrid/bonus_count_spearman_window") == [pytest.approx(1.0)]
    assert writer.values("minigrid/bonus_count_slope_window") == [pytest.approx(-0.5)]


def test_log_log_slope_edge_cases():
    assert log_log_slope(np.array([2.0, 8.0]), np.array([4.0, 1.0])) == pytest.approx(-1.0)
    assert np.isnan(log_log_slope(np.array([1.0, 2.0]), np.array([3.0, 3.0])))  # one visit count only
    # a bonus of 0 is left out: what remains has a single visit count
    assert np.isnan(log_log_slope(np.array([0.0, 2.0, 3.0]), np.array([1.0, 5.0, 5.0])))


def test_window_survives_resume_and_is_saved(tmp_path):
    log = MiniGridLogger(DOORKEY, NO_STICKY, bonus_window=2)
    writer = FakeWriter()
    for r in (1.0, 2.0, 3.0):
        log.on_step(fake_infos([(1, 1), (2, 2)]), np.array([r, r]), writer, 0)
        log.log_iteration(writer, 0)
    log.on_step(fake_infos([(3, 3)]), np.array([9.0]), writer, 0)  # unfinished iteration

    copy = MiniGridLogger(DOORKEY, NO_STICKY, bonus_window=2)
    copy.load_state(log.state())
    assert np.array_equal(copy.window_mean_int_reward(), log.window_mean_int_reward(), equal_nan=True)
    assert np.array_equal(copy.iter_visits, log.iter_visits)

    log.save_arrays(str(tmp_path), update=3)
    saved = np.load(tmp_path / "minigrid_cells_000003.npz")
    assert saved["bonus_window"] == 2
    assert np.array_equal(saved["window_visits"], log.window_visits())
    assert np.array_equal(saved["window_mean_int_reward"], log.window_mean_int_reward(), equal_nan=True)


def test_bonus_window_must_be_positive():
    with pytest.raises(ValueError):
        MiniGridLogger(DOORKEY, NO_STICKY, bonus_window=0)


# ---------------------------------------------------------------- wired into ppo_rnd.py
def run_training(tmp_path, *extra):
    """Short ppo_rnd.py run in tmp_path: 2 envs x 16 steps = 32 steps per iteration, 4 iterations."""
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "ppo_rnd.py"
    cmd = [sys.executable, str(script), "--env-id", DOORKEY, "--num-envs", "2", "--num-steps", "16",
           "--num-iterations-obs-norm-init", "1", "--total-timesteps", "128", "--vector-mode", "sync",
           "--checkpoint-every", "1", "--checkpoint-dir", str(tmp_path / "ck"), "--mg-bonus-window", "2", *extra]
    out = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    return out.stdout


def test_training_run_logs_minigrid_stats_and_resumes(tmp_path):
    import glob

    import torch
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    run_training(tmp_path, "--stop-after-iterations", "1")
    (run_dir,) = glob.glob(str(tmp_path / "ck" / "*"))
    first = np.load(f"{run_dir}/minigrid_cells_000001.npz")
    assert first["visits"].sum() == 32  # every training step counted once (2 envs x 16 steps)

    run_training(tmp_path, "--resume", run_dir)  # iterations 2 to 4, counts continue
    last = np.load(f"{run_dir}/minigrid_cells_000004.npz")
    assert (last["visits"] >= first["visits"]).all()
    checkpoint = torch.load(f"{run_dir}/latest.pt", weights_only=False)
    assert last["visits"].sum() == checkpoint["global_step"] == 4 * 32  # one count per agent step
    assert last["window_visits"].sum() == 2 * 32  # --mg-bonus-window 2: the last 2 iterations
    assert np.array_equal(checkpoint["minigrid"]["visits"], last["visits"])

    (tb_dir,) = glob.glob(str(tmp_path / "runs" / "*"))
    acc = EventAccumulator(tb_dir)
    acc.Reload()
    tags = set(acc.Tags()["scalars"])
    assert {"minigrid/cells_visited_share", "minigrid/rooms_visited", "minigrid/bonus_count_spearman",
            "minigrid/bonus_count_spearman_window", "minigrid/bonus_count_slope_window"} <= tags
